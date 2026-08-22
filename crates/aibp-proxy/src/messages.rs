//! `POST /v1/messages` — Anthropic Messages API, any upstream.
//!
//! Two dispatch paths share this entry point:
//!
//! - **Anthropic upstream** (`Model.provider == anthropic`) — byte-for-byte
//!   passthrough to `{api_base}/v1/messages`. Preserves features the
//!   gateway-internal `ChatFormat` can't lossily round-trip (cache_control,
//!   thinking blocks, tool_use, image blocks). Adds `x-api-key` +
//!   `anthropic-version` headers, rewrites the `model` field to the
//!   upstream id, and relays the SSE response frame-by-frame — every byte
//!   as the provider wrote it except the caller-facing `model` name, which
//!   is restamped on `message_start` (see [`crate::model_echo`]).
//!
//! - **Non-Anthropic upstream** (`Model.provider == openai|gemini|deepseek`)
//!   — translates the Anthropic-shape body to the gateway's internal
//!   [`ChatFormat`], dispatches through the [`Hub`] to the matching
//!   [`Bridge`], and re-encodes the bridge's [`ChatResponse`] / chunk
//!   stream as Anthropic JSON or Anthropic SSE events
//!   (`message_start` / `content_block_*` / `message_delta` /
//!   `message_stop`). The translation helpers live in
//!   `aibp-provider-anthropic::wire`. Content blocks translate per the
//!   LiteLLM map (#722): text / image / document / tool_use /
//!   tool_result; thinking history blocks drop (non-replayable on the
//!   OpenAI wire).
//!
//! Both paths share the same auth, model lookup, allowed_models check,
//! access-log emission, metrics labels, and health tracker hooks.
//!
//! Errors use the Anthropic-shape envelope
//! `{type:"error", error:{type, message}}` (per
//! <https://docs.anthropic.com/en/api/errors>) so Claude SDKs and the
//! official `anthropic-sdk-python` envelope parser see a wire shape they
//! recognise. The inner `error.type` follows the Anthropic SDK's strict
//! `ErrorType` literal — `authentication_error` / `rate_limit_error` /
//! `api_error` / etc. — NOT the OpenAI envelope's DP-stable taxonomy.
//! See [`crate::error::ProxyError::into_anthropic_response`] for the
//! status-to-type mapping. (`/v1/chat/completions` continues to emit
//! the OpenAI-shape envelope with its DP-stable taxonomy.)

use aibp_core::AppliedGuardrail;
use aibp_obs::{
    content_capture_cap, AccessLog, CapturedContent, LatencyLabels, UsageEvent, UsageLabels,
};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use uuid::Uuid;

use crate::attempt::RecordsStreamRefusal;
use crate::attempt::{
    attempt_error_from_proxy, attempt_reached_upstream, ms_since, AttemptInfo, AttemptRecord,
    RoutingTelemetry,
};
use crate::auth::AuthenticatedKey;
use crate::chat::sanitize_tag;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;
use crate::usage_attr::total_tokens_with_cache;

/// Anthropic API version header value injected on every forwarded request.
/// Shared with the `/v1/messages/count_tokens` handler so both Anthropic
/// passthrough paths pin the same version.
pub(crate) const ANTHROPIC_VERSION: &str = "2023-06-01";

pub async fn messages(
    State(state): State<ProxyState>,
    auth: Result<AuthenticatedKey, ProxyError>,
    client: ClientContext,
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    // Catch extractor rejections (auth fail / malformed JSON) HERE
    // and re-wrap as Anthropic envelope. Without this, axum's default
    // `IntoResponse for ProxyError` emits the OpenAI shape, which the
    // Claude SDK can't parse on a /v1/messages 401/400 response
    // (#336). Same envelope policy as dispatch-side errors below.
    let auth = match auth {
        Ok(a) => a,
        Err(e) => return e.into_anthropic_response(),
    };
    let started = Instant::now();
    let Json(mut body) = match body {
        Ok(j) => j,
        Err(rej) => {
            // Classify the body-extractor failure (malformed JSON vs
            // 413 cap vs transport read error) via the shared helper so
            // /v1/messages and /v1/messages/count_tokens stay in lockstep
            // on the discrimination rules, then answer through `reject`,
            // which renders the Anthropic-shape envelope the Claude SDK
            // can parse (#336) and emits the access log + metrics.
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/messages",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::Anthropic,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    crate::span_facts::note_request(
        &client,
        body.as_object()
            .map(aibp_obs::GenAiRequestParams::from_anthropic_messages),
    );
    let api_key_id = auth.entry.id.clone();

    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    // One snapshot for the whole request (#941): the handle this already
    // loaded to resolve the model now also serves dispatch, the terminal
    // metric emits and the usage events, instead of each loading its own.
    let snapshot = state.snapshot.load();
    let model_id = crate::model_resolve::resolve_model(&snapshot, &model_name)
        .map(|e| e.id.clone())
        .unwrap_or_default();

    // Filled by `dispatch` once the per-request guardrail chain resolves;
    // read below to attach `applied_guardrails` to the telemetry event on both
    // the success and failure (input-block) paths (#379).
    let mut applied_guardrails: Vec<AppliedGuardrail> = Vec::new();
    // Filled by `dispatch` with per-detector PII mask counts (#932), same
    // dual-path lifecycle as `applied_guardrails`. Streaming output counts
    // travel via the stream builders' end-of-stream emit instead.
    let mut redaction_counts = crate::redact::RedactionCounts::new();
    // Filled by `dispatch` with monitor-mode guardrail observations
    // (AIBP-Cloud#562), same lifecycle as `redaction_counts`.
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    // Filled by `dispatch` with the request's ENFORCE-mode audit handle
    // (AIBP-Cloud#1330 / #1024), same dual-path lifecycle again — the
    // input-block path is exactly where a `blocked` hit is recorded.
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // #890 req-1: capture the client's streaming intent before dispatch
    // (which mutates the body).
    let stream_requested = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    match dispatch(
        &state,
        &snapshot,
        &auth,
        &mut body,
        &request_id,
        started,
        &client,
        &mut applied_guardrails,
        &mut redaction_counts,
        &mut monitor_hits,
        &mut audit,
    )
    .await
    {
        Ok(DispatchOutcome {
            response,
            provider_label,
            upstream_protocol,
            provider_key_id,
            upstream_model,
            metrics,
            usage_handled_by_stream,
            routing,
            captured_content,
            output_redactions,
            output_monitor_hits,
        }) => {
            // #932: fold the non-streaming response-side mask counts into
            // the per-request total before the terminal emit below.
            crate::redact::merge_counts(&mut redaction_counts, output_redactions);
            monitor_hits.extend(output_monitor_hits);
            let elapsed = started.elapsed();
            let status = response.status().as_u16();
            // ONE ProviderKey lookup for both the metric emit and the
            // winner's usage event below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &provider_key_id);
            let request_upstream = crate::request_metrics::Upstream {
                provider: &provider_label,
                model: &model_name,
                upstream_model: &upstream_model,
                pk: pk.labels(),
                stream: stream_requested,
                is_fallback: routing.fallback_count() > 0,
            };
            // Conjoined with the request's own streaming flag rather than
            // resting on `usage_handled_by_stream` alone: a family that ever
            // reuses that flag to mean "already emitted" on a BUFFERED path,
            // the way chat's ensemble does, would park a line with no later
            // emitter to write it — and lose it silently.
            if stream_requested && usage_handled_by_stream {
                // A streamed response has no outcome yet: the head exists, nothing
                // has been delivered, and whether the caller reads it to the end
                // or walks away is minutes from being known. Park the line and
                // let whichever terminal emitter ends the request write it, with
                // that emitter's status, tokens and message (AIBP-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/messages",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&provider_label, &model_name)
                    .with_routing(&routing),
                    crate::request_metrics::PendingRequestMetrics::at_stream_end(
                        &state,
                        "/v1/messages",
                        crate::request_metrics::Caller::new(&auth),
                        request_upstream,
                        started,
                    ),
                );
            } else {
                emit_access_log(
                    &model_name,
                    &provider_label,
                    &api_key_id,
                    status,
                    elapsed,
                    &request_id,
                    Some(metrics.provider_request_id.as_str()),
                    &routing,
                    None,
                );
                crate::request_metrics::record(
                    &state,
                    "/v1/messages",
                    crate::request_metrics::Caller::new(&auth),
                    request_upstream,
                    status,
                    elapsed,
                );
            }
            // Per #655: one zero-token UsageEvent per failed attempt that
            // preceded the winner (non-streaming failover). No-op for a
            // first-try success and for the single-attempt streaming path.
            emit_failed_attempts_anthropic(
                &state,
                &snapshot,
                &request_id,
                &api_key_id,
                &provider_label,
                &model_name,
                &upstream_model,
                crate::request_metrics::Caller::new(&auth),
                &client,
                &applied_guardrails,
                &routing,
                // The winner's success event carries the content.
                /* content_for_last */
                None,
                // ...and the terminal trace spans.
                /* terminal_last */
                false,
                // These are the attempts a WINNER superseded — the request
                // was served, so no guardrail refused it.
                /* guardrail_blocked */
                false,
                &audit,
            );
            if !usage_handled_by_stream {
                // Winning-attempt classification (#655). Direct models have
                // no recorded attempt → AttemptInfo defaults (index 0,
                // "initial", empty target). The streaming path emits the
                // winner from its Drop guard, so it is skipped here.
                let winner = routing.winner();
                // AIBP-Cloud#790: the event's model_id is the winning
                // TARGET's id so pricing resolves against it.
                let event_model_id = winner
                    .map(|w| w.target_model_id.as_str())
                    .unwrap_or(&model_id);
                let attempt = winner.map(AttemptInfo::from_record).unwrap_or_default();
                // `latency_ms` is scoped to the winning attempt: the failed
                // attempts before it emitted their own events above, so
                // `elapsed` (whole request) would double-count them. The
                // access log carries the user-perceived total.
                let winner_latency = winner
                    .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                    .unwrap_or(elapsed);
                // Non-streaming: the caller waited for the complete response,
                // which is exactly the request clock. (The streaming paths
                // stamp this from inside the stream and skip this branch.)
                let mut metrics = metrics;
                metrics.downstream_latency_ms = crate::attempt::measured_ms(elapsed);
                emit_anthropic_usage_event(
                    &state,
                    &snapshot,
                    &pk,
                    upstream_protocol,
                    &request_id,
                    event_model_id,
                    &api_key_id,
                    &provider_label,
                    &model_name,
                    &model_name,
                    &upstream_model,
                    crate::request_metrics::Caller::new(&auth),
                    status,
                    winner_latency,
                    metrics,
                    &client,
                    attempt,
                    // The winner served the caller — nothing refused it.
                    /* guardrail_blocked */
                    false,
                    applied_guardrails.clone(),
                    redaction_counts.clone(),
                    monitor_hits.clone(),
                    captured_content,
                    /* terminal */ true,
                    /* dispatched */ true,
                    &audit,
                );
            }
            response
        }
        Err(MessagesDispatchError { err, routing }) => {
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                &model_name,
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                None,
                &routing,
                Some(&err),
            );
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // #890 req-2: count the FAILED request on the rich request metrics
            // so a success rate is computable (denominator incl. failures).
            // AIBP-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/messages",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(
                    metric_model.as_ref(),
                    stream_requested,
                    routing.fallback_count() > 0,
                ),
                status,
                elapsed,
            );
            // AIBP-Cloud#1428: a guardrail refusal IS this failure, so the
            // terminal event must say so — it is what the dashboard's
            // "Guardrail blocks" view filters on. Every other 4xx/5xx class
            // leaves the flag alone.
            let guardrail_blocked = err.is_guardrail_block();
            // AIBP-Cloud#1013: failed requests carry the (post-mask)
            // request body so a 4xx/5xx can be triaged from the log alone.
            // Same opt-in gate and cap as the success path; 401/403 stay
            // body-less (a 401 here is upstream-auth passthrough — caller
            // 401s are rejected by the auth extractor before any event
            // exists) (the body adds nothing to an authorization failure).
            let mut failure_content = if status == 401 || status == 403 {
                None
            } else {
                content_capture_cap(
                    snapshot
                        .observability_exporters
                        .entries()
                        .iter()
                        .map(|e| &e.value),
                )
                .map(|cap| {
                    CapturedContent::new(
                        &serde_json::to_string(&body).unwrap_or_default(),
                        "",
                        cap as usize,
                    )
                })
            };
            // When every target failed there is no terminal event below —
            // the content rides the last failed attempt instead.
            let content_for_last = if !routing.attempts.is_empty() {
                failure_content.take()
            } else {
                None
            };
            // Per #655: emit one zero-token UsageEvent per FAILED attempt so
            // the dashboard's Logs tab surfaces each failed upstream try.
            emit_failed_attempts_anthropic(
                &state,
                &snapshot,
                &request_id,
                &api_key_id,
                "unknown",
                &model_name,
                "unknown",
                crate::request_metrics::Caller::new(&auth),
                &client,
                &applied_guardrails,
                &routing,
                content_for_last,
                // All-failed: the last failed attempt is the terminal
                // emission; the pre-dispatch branch below covers empty.
                /* terminal_last */
                !routing.attempts.is_empty(),
                guardrail_blocked,
                &audit,
            );
            // Pre-dispatch failure (model-not-found, auth, budget, guardrail
            // block before any upstream attempt) records no attempts — emit a
            // single terminal event carrying the failure class. When attempts
            // were recorded, each was already emitted above.
            if routing.attempts.is_empty() {
                emit_anthropic_usage_event(
                    &state,
                    &snapshot,
                    &crate::usage_attr::ResolvedPk::unresolved(),
                    // No attempt won, so no wire was spoken.
                    aibp_gateway::UPSTREAM_PROTOCOL_UNKNOWN,
                    &request_id,
                    &crate::attribution::unattempted_model_id(&model_name),
                    &api_key_id,
                    "unknown",
                    &model_name,
                    &model_name,
                    "unknown",
                    crate::request_metrics::Caller::new(&auth),
                    status,
                    elapsed,
                    AnthropicUsageMetrics::default(),
                    &client,
                    AttemptInfo {
                        kind: "initial".to_string(),
                        error_class: crate::attempt::error_class(&err).to_string(),
                        error_message: crate::attempt::gateway_error_message(&err),
                        ..Default::default()
                    },
                    guardrail_blocked,
                    applied_guardrails.clone(),
                    // Input masking may have fired before the failure.
                    redaction_counts.clone(),
                    monitor_hits.clone(),
                    failure_content.take(),
                    /* terminal */ true,
                    // Pre-dispatch failure: no upstream was contacted.
                    /* dispatched */
                    false,
                    &audit,
                );
            }
            // /v1/messages must return Anthropic-shape error envelope
            // `{type:"error", error:{type, message}}` so Claude SDKs
            // can parse it — closes #336. The DP-stable taxonomy
            // (`upstream_error`, `invalid_api_key`, …) is preserved
            // on the nested `error.type` per ai-gateway#327.
            err.into_anthropic_response()
        }
    }
}

/// Emit one zero-token `UsageEvent` per FAILED attempt of a `/v1/messages`
/// request (#655). The winner / pre-dispatch event is emitted separately.
/// No-op when there are no failed attempts. Each event shares `request_id`.
#[allow(clippy::too_many_arguments)]
fn emit_failed_attempts_anthropic(
    state: &ProxyState,
    snap: &aibp_core::AibpSnapshot,
    request_id: &str,
    api_key_id: &str,
    provider: &str,
    model: &str,
    upstream_model: &str,
    caller: crate::request_metrics::Caller<'_>,
    client: &ClientContext,
    applied_guardrails: &[AppliedGuardrail],
    routing: &RoutingTelemetry,
    // AIBP-Cloud#1013: when every target failed there is no terminal
    // event, so the captured request body rides the LAST failed attempt —
    // the one whose status the caller saw. Other attempts (and the
    // success-path caller) stay content-less.
    mut content_for_last: Option<CapturedContent>,
    // AIBP-Cloud#1279: on the all-failed path the LAST failed attempt's
    // event is the request's terminal emission, so it carries the trace's
    // SERVER + logical spans. False on the success path.
    terminal_last: bool,
    // Whether the request ended in a guardrail refusal (AIBP-Cloud#1428).
    // Rides the same event as the audit handle below, for the same reason.
    guardrail_blocked: bool,
    // The request's enforced-guardrail audit handle (AIBP-Cloud#1330);
    // stamped only on the event this call marks terminal.
    audit: &crate::usage_attr::GuardrailAudit,
) {
    let last_failed = routing.attempts.iter().rposition(|a| !a.success);
    for (i, rec) in routing
        .attempts
        .iter()
        .enumerate()
        .filter(|(_, a)| !a.success)
    {
        let content = if Some(i) == last_failed {
            content_for_last.take()
        } else {
            None
        };
        let pk = crate::usage_attr::ResolvedPk::resolve(snap, &rec.provider_key_id);
        emit_anthropic_usage_event(
            state,
            snap,
            &pk,
            // A failed attempt may not have got as far as choosing a
            // route, so the key's own wire is the best available answer.
            pk.labels().protocol(),
            request_id,
            // Each failed attempt records the TARGET it actually hit
            // (AIBP-Cloud#790), not the group it was resolved from.
            &rec.target_model_id,
            api_key_id,
            provider,
            model,
            model,
            upstream_model,
            caller,
            rec.status,
            Duration::from_millis(u64::from(rec.latency_ms)),
            AnthropicUsageMetrics::default(),
            client,
            AttemptInfo::from_record(rec),
            guardrail_blocked,
            applied_guardrails.to_vec(),
            // Failed attempts carry no per-request redaction detail; the
            // terminal (winner / pre-dispatch) event does.
            crate::redact::RedactionCounts::new(),
            Vec::new(),
            content,
            /* terminal */ terminal_last && Some(i) == last_failed,
            // The record's own network-boundary fact: a rate-limit-refused
            // attempt never reached an upstream.
            /* dispatched */
            rec.dispatched,
            audit,
        );
    }
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    auth: &AuthenticatedKey,
    body: &mut Value,
    request_id: &str,
    started: Instant,
    client: &ClientContext,
    // Out-param: filled with the resolved chain's `{kind, hook}` set as soon as
    // the guardrail chain resolves, so `messages()` can attach it to telemetry
    // on both the success and error (input-block) paths. Empty for requests
    // rejected before resolution. The streaming paths capture the same set
    // directly from `resolved_chain` for their end-of-stream emit.
    applied_out: &mut Vec<AppliedGuardrail>,
    // Out-param: per-detector PII mask counts (#932), same lifecycle as
    // `applied_out`. Streaming output counts travel via the stream
    // builders' own end-of-stream emit instead.
    redactions_out: &mut crate::redact::RedactionCounts,
    // Out-param: monitor-mode guardrail observations (AIBP-Cloud#562),
    // same lifecycle as `redactions_out`.
    monitor_hits_out: &mut Vec<aibp_core::GuardrailMonitorHit>,
    // Out-param: the request's ENFORCE-mode audit handle, cloned off the
    // resolved chain at the same point `applied_out` is filled
    // (AIBP-Cloud#1330).
    audit_out: &mut crate::usage_attr::GuardrailAudit,
) -> Result<DispatchOutcome, MessagesDispatchError> {
    // Extract and resolve model.
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ProxyError::InvalidRequest("`model` field missing".into()))?
        .to_string();

    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;

    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()).into());
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client.source_ip)?;

    // #448 (#22): /v1/messages must run input guardrails like
    // /v1/chat/completions — previously prompts reached the upstream without
    // any content/DLP check. Translate the Anthropic-shaped body into the
    // internal ChatFormat and run the resolved input guardrail chain; a Block
    // short-circuits before dispatch. (Input Rewrite/Bypass on this endpoint
    // is not yet applied to the outgoing Anthropic body — only Block is
    // enforced here.)
    //
    // #542: run this BEFORE the rate-limit reservation so a content-policy
    // block doesn't burn an RPM slot (matching /v1/chat/completions).
    let guardrail_ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    // Arc so the chain can be cloned into the streaming-response body
    // (which outlives this handler) for end-of-stream output guardrails.
    let resolved_chain = std::sync::Arc::new(state.guardrail_index.resolve(&guardrail_ctx));
    // Surface the applied `{kind, hook}` set to the caller so the telemetry
    // event records which guardrails governed the request even when the input
    // check below blocks it (#379 / closes the anthropic gap in #519).
    *applied_out = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();
    'input_screen: {
        if resolved_chain.is_empty() {
            break 'input_screen;
        }
        // Fail CLOSED when the body cannot be parsed into something
        // scannable. This used to be `if let Ok(chat) = ...`, so a shape
        // the gateway's Anthropic parser rejects skipped the guardrail
        // and was forwarded upstream anyway — the check was only as
        // complete as the parser, and the parser lags the provider by
        // construction. `/mcp` already takes this arm on an unscannable
        // body; this is the same rule on the LLM side.
        let chat = match aibp_provider_anthropic::parse_inbound_request_for_scan(body) {
            Ok(chat) => chat,
            // ...but only a guardrail that would have READ the request AND
            // refuses when it cannot evaluate can be the reason it is
            // refused. An output-hook-only chain is never offered this
            // body, and a `fail_open: true` row asked for the opposite
            // disposition; either way the body leaves exactly as it would
            // with no guardrail configured at all.
            Err(err)
                if !aibp_guardrails::Guardrail::refuses_unevaluable_input(
                    resolved_chain.as_ref(),
                ) =>
            {
                tracing::debug!(
                    guardrail_hook = "input",
                    model = %model_name,
                    error = %err,
                    "cannot scan /v1/messages body for guardrails; nothing \
                     attached both reads the request and fails closed",
                );
                // The request goes upstream unscreened, so it is a bypass
                // even though no member ran to report one — recorded under
                // the tag the fail-CLOSED direction refuses with, so one
                // unscannable body reads the same whichever way the chain
                // is configured.
                resolved_chain.record_unevaluable_input_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                break 'input_screen;
            }
            Err(err) => {
                tracing::warn!(
                    guardrail_hook = "input",
                    model = %model_name,
                    error = %err,
                    "cannot scan /v1/messages body for guardrails; blocking",
                );
                return Err(crate::error::guardrail_block_error(
                    "request",
                    None,
                    Some(crate::error::TAG_UNSCANNABLE_BODY),
                )
                .into());
            }
        };
        let (verdict, hits) = aibp_guardrails::Guardrail::check_input_non_segment_observed(
            resolved_chain.as_ref(),
            &chat,
        )
        .await;
        monitor_hits_out.extend(hits);
        // Segment pass: one Bedrock call over the body's text slots;
        // an ANONYMIZE disposition writes the masked text back into
        // the Anthropic-native body (#932 bedrock follow-up).
        // Signed `thinking` blocks go in as SCAN-ONLY text: a segment
        // kind's block rule must still fire on them, and the block itself
        // must come back byte-identical (#1104). The walker below cannot
        // carry them — it is also the write-back path.
        let signed_reasoning = crate::redact::anthropic_signed_reasoning_texts(body);
        let verdict = crate::redact::moderate_body_scanning(
            resolved_chain.as_ref(),
            crate::redact::Direction::Input,
            Some(chat.model.as_str()),
            verdict,
            redactions_out,
            monitor_hits_out,
            signed_reasoning,
            |g| crate::redact::redact_anthropic_request(g, body),
        )
        .await;
        if let aibp_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // AIBP-Cloud#1013: mask before returning so the failure
            // content capture exports post-mask text (see chat.rs).
            crate::redact::merge_counts(
                redactions_out,
                crate::redact::redact_anthropic_request(resolved_chain.as_ref(), body),
            );
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %model_name,
                reason = %reason,
                "guardrail blocked /v1/messages request",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            )
            .into());
        }
        // #932: mask-action PII rules rewrite the Anthropic-native body in
        // place AFTER the block check passes — both the passthrough and the
        // cross-provider bridge forward from this body, so the masked text
        // is what reaches the upstream.
        crate::redact::merge_counts(
            redactions_out,
            crate::redact::redact_anthropic_request(resolved_chain.as_ref(), body),
        );
    }

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    // `Option` so the winning streaming attempt can `take()` the reservation
    // and carry it into the end-of-stream guard (#688); non-streaming / failed
    // attempts leave it in place for the post-dispatch commit or a retry.
    let mut reservation =
        Some(crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?);

    // Resolve the attempt list. For a Model Group (routing model) this
    // walks `routing.targets` and health-filters them; for a direct
    // model it's just the model itself. Shared with /v1/chat/completions
    // so both endpoints dispatch Model Groups identically (#471).
    let budget_gate = crate::budget::gate(state, snapshot);
    let attempt_models = crate::routing::resolve_attempt_models(
        &state.routing,
        &state.runtime_status,
        &state.pricing,
        snapshot,
        &model_name,
        &model_entry.id,
        &model_entry.value,
        crate::routing::RoutingRequest {
            tags: &client.routing_tags,
            headers: Some(&client.headers),
            api_key_id: auth.entry.id.as_str(),
            source_ip: &client.source_ip,
            context_origin: None,
            budget: Some(&budget_gate),
        },
    )?;

    let retry_on_429 = model_entry
        .value
        .routing
        .as_ref()
        .map(|r| r.retry_on_429_or_default())
        .unwrap_or(false);
    let fallback_statuses: &[u16] = model_entry
        .value
        .routing
        .as_ref()
        .map(|r| r.fallback_on_statuses_or_default())
        .unwrap_or(&[]);
    // Routing target names only matter on the telemetry for a real Model
    // Group; a direct model leaves `attempt_model` empty (its `model_id`
    // already identifies it), matching chat.rs.
    // NOTE: deliberately narrower than chat's `routing.is_some() ||
    // is_semantic()`. The quota gate defers model-property policies on any
    // routing/ensemble/semantic PARENT (`ModelRateLimit::routing_parent`),
    // expecting the per-target pass to reserve them — which only runs when
    // this flag is true. Safe today because semantic/ensemble parents
    // cannot successfully dispatch on this endpoint (no provider →
    // pre-dispatch 4xx); if this endpoint ever grows semantic support,
    // widen this flag or the deferred policies are silently skipped.
    let is_routing_request = model_entry.value.routing.is_some();
    let mut routing = RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client.trace.clone());

    // Walk targets, failing over to the next only on a retryable upstream
    // failure. A 4xx / config error is returned as-is — retrying other
    // targets won't help. Streaming and non-streaming share this loop:
    // `dispatch_to_target` branches internally and, for streaming, only
    // returns Ok once the first chunk has arrived under `stream_timeout`
    // (#554) — so the 200 is committed to exactly one target and a slow
    // first chunk fails over like any other retryable error. Each attempt
    // (initial / same-target retry / fallover) becomes its own per-attempt
    // record (#655).
    let n = attempt_models.len();
    let mut last_err: Option<ProxyError> = None;
    'targets: for (i, target) in attempt_models.iter().enumerate() {
        let pk_id = crate::dispatch::resolve_provider_key(snapshot, &target.model)
            .map(|e| e.id.clone())
            .unwrap_or_default();
        // How many times to re-hit the SAME target (with backoff) on a
        // retryable failure before failing over to the next target.
        // Honoured here exactly like chat.rs (#641), and resolved per target
        // so a direct model gets a budget too — it used to be pinned at zero
        // because the knob only existed on the group.
        let budget = crate::routing::effective_retries(
            &target.model,
            crate::routing::group_retries_of(&model_entry.value),
            state.default_retries,
            i + 1 < n,
        );
        // Deadlines resolved target → group → deployment default, next to
        // the retry budget so the two knobs stay in lockstep.
        let timeouts = crate::routing::effective_timeouts(
            &target.model,
            Some(&model_entry.value),
            state.default_timeouts,
        );
        for attempt_idx in 0..=budget.attempts {
            // Upstream `Retry-After` when the last failure carried one, else
            // exponential backoff + jitter, before re-hitting the SAME target
            // (#641); cross-target fall-over (the outer loop) stays immediate.
            if attempt_idx > 0 {
                let hint = last_err.as_ref().and_then(|e| match e {
                    ProxyError::Bridge(be) => crate::routing::retry_after_hint(be),
                    _ => None,
                });
                tokio::time::sleep(crate::routing::retry_backoff(attempt_idx as u32, hint)).await;
            }
            let target_model = if is_routing_request {
                target.model.display_name.clone()
            } else {
                String::new()
            };
            let (idx, kind) = routing.begin_attempt(crate::attempt::AttemptTarget {
                display_name: &target.model.display_name,
                target_model: &target_model,
                model_id: &target.id,
            });
            // Reserve THIS target's own model rate-limit layers before
            // dispatching to it (AIBP-Cloud#1087). Over-limit → record a
            // 429 attempt and move on to the remaining targets in strategy
            // order (same-target retries can't help — the window won't
            // reset mid-loop).
            let mut member_reservation = match crate::quota::reserve_routing_target(
                state,
                snapshot,
                auth,
                is_routing_request.then_some(crate::quota::RoutingParent {
                    name: &model_entry.value.display_name,
                    entry_id: &model_entry.id,
                }),
                &target.model.display_name,
                &target.id,
                &target.model,
            )
            .await
            {
                Ok(r) => r,
                Err(e) => {
                    routing.record(
                        state,
                        AttemptRecord {
                            index: idx,
                            kind,
                            target_model,
                            target_model_id: target.id.clone(),
                            provider_key_id: pk_id.clone(),
                            status: 429,
                            success: false,
                            error_class: "rate_limit_exceeded".to_string(),
                            error_message: e.to_string(),
                            latency_ms: 0,
                            dispatched: false,
                        },
                    );
                    last_err = Some(e);
                    continue 'targets;
                }
            };
            let attempt_started = Instant::now();
            match dispatch_to_target(
                state,
                snapshot,
                body,
                target,
                timeouts,
                &model_name,
                request_id,
                started,
                attempt_started,
                &auth.entry.id,
                &crate::request_metrics::Owned::from_auth(auth),
                resolved_chain.clone(),
                client,
                AttemptInfo {
                    index: idx,
                    kind: kind.to_string(),
                    model: target_model.clone(),
                    ..Default::default()
                },
                &mut reservation,
                &mut member_reservation,
                redactions_out.clone(),
                monitor_hits_out.clone(),
            )
            .await
            {
                Ok(mut outcome) => {
                    let latency_ms = ms_since(attempt_started);
                    // Feed the least_latency EWMA for this target.
                    state.runtime_status.record_latency(&target.id, latency_ms);
                    routing.record(
                        state,
                        AttemptRecord {
                            index: idx,
                            kind,
                            target_model,
                            target_model_id: target.id.clone(),
                            provider_key_id: outcome.provider_key_id.clone(),
                            status: 200,
                            success: true,
                            error_class: String::new(),
                            error_message: String::new(),
                            latency_ms,
                            dispatched: true,
                        },
                    );
                    outcome.routing = routing;
                    // #911 [21]: commit the reserved layers with the actual
                    // token cost so TPM/TPD is enforced for /v1/messages like
                    // chat + embeddings. The non-streaming path carries the
                    // counts in `outcome.metrics` and commits here; the
                    // streaming path already `take()`-d the reservation into its
                    // end-of-stream guard (#688), so `reservation` is `None` and
                    // this is skipped.
                    if !outcome.usage_handled_by_stream {
                        if let Some(mut r) = reservation.take() {
                            // Fold this target's model-layer reservation in
                            // (AIBP-Cloud#1087) so one commit bills the
                            // member's TPM/TPD too. Already `None` when the
                            // streaming path folded it into the guard.
                            if let Some(member) = member_reservation.take() {
                                r.merge(member);
                            }
                            let total = total_tokens_with_cache(
                                outcome.metrics.prompt_tokens,
                                outcome.metrics.completion_tokens,
                                outcome.metrics.cache_creation_tokens,
                                outcome.metrics.cache_read_tokens,
                            );
                            r.commit_tokens(total).await;
                        }
                    }
                    return Ok(outcome);
                }
                Err(e) => {
                    let retryable = matches!(
                        &e,
                        ProxyError::Bridge(be) if crate::routing::is_retryable(be, retry_on_429, fallback_statuses)
                    );
                    crate::routing::log_attempt_failure(
                        request_id,
                        &target.model.display_name,
                        attempt_idx + 1,
                        &e,
                        retryable,
                        fallback_statuses,
                    );
                    let (error_class, error_message) = attempt_error_from_proxy(&e);
                    routing.record(
                        state,
                        AttemptRecord {
                            index: idx,
                            kind,
                            target_model,
                            target_model_id: target.id.clone(),
                            provider_key_id: pk_id.clone(),
                            status: e.status().as_u16(),
                            success: false,
                            error_class,
                            error_message,
                            latency_ms: ms_since(attempt_started),
                            dispatched: attempt_reached_upstream(&e),
                        },
                    );
                    // See `RetryBudget::covers`: a default budget skips
                    // same-target retries for timeouts; fail-over is unaffected.
                    let budget_covers = match &e {
                        ProxyError::Bridge(be) => budget.covers(be),
                        _ => true,
                    };
                    last_err = Some(e);
                    // Non-retryable → stop entirely (retrying or failing over
                    // won't help). Retryable → re-hit the same target until
                    // `retries` is exhausted, then fall over to the next target
                    // if there is one.
                    if !retryable {
                        break 'targets;
                    }
                    if attempt_idx == budget.attempts || !budget_covers {
                        if i + 1 >= n {
                            break 'targets;
                        }
                        break;
                    }
                }
            }
        }
    }
    Err(MessagesDispatchError {
        err: last_err.unwrap_or(ProxyError::ProviderUnavailable),
        routing,
    })
}

/// Dispatch one concrete (non-routing) target Model. Branches on the wire
/// protocol the target's upstream speaks (`dispatch::speaks_anthropic`):
/// Anthropic-protocol upstreams go through the byte-for-byte passthrough,
/// everything else through the cross-provider translation.
#[allow(clippy::too_many_arguments)]
async fn dispatch_to_target(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    body: &Value,
    target: &crate::routing::AttemptModel,
    // Deadlines resolved by the caller across target → group → deployment
    // default (`routing::effective_timeouts`); this fn only applies them.
    timeouts: crate::routing::TimeoutBudget,
    model_name: &str,
    request_id: &str,
    started: Instant,
    // When THIS attempt began. The streaming paths' end-of-stream
    // UsageEvent reports `attempt_started.elapsed()` so `latency_ms` stays
    // scoped to the attempt, matching the failed-attempt events and the
    // non-streaming winner (`usage.rs` #655 contract).
    attempt_started: Instant,
    api_key_id: &str,
    // The authenticated caller's metric identity, names included —
    // resolved once from the principal rather than looked up again.
    caller: &crate::request_metrics::Owned,
    resolved_chain: std::sync::Arc<aibp_guardrails::GuardrailChain>,
    client: &ClientContext,
    // Winning-attempt classification (#655) — used by the streaming paths
    // whose Drop guard owns the UsageEvent emit. Non-streaming paths emit
    // from the handler and ignore it.
    attempt: AttemptInfo,
    // #688: the streaming paths `take()` this to carry the concurrency hold +
    // post-stream token accounting into the end-of-stream guard. Left in place
    // on the non-streaming / error paths for the handler to commit or retry.
    reservation: &mut Option<aibp_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (routing dispatch only,
    // AIBP-Cloud#1087). The streaming path folds it into `reservation`
    // before the take above so the end-of-stream guard covers the member's
    // limits; the non-streaming path leaves it for the handler to commit
    // alongside `reservation`.
    member_reservation: &mut Option<aibp_ratelimit::MultiReservation>,
    // Input-side PII mask counts (#932) — the streaming paths merge these
    // into their end-of-stream telemetry emit (the non-streaming emit
    // happens in `messages()`, which already holds them).
    input_redactions: crate::redact::RedactionCounts,
    // Input-side monitor hits (AIBP-Cloud#562), same lifecycle as
    // `input_redactions`.
    input_monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
) -> Result<DispatchOutcome, ProxyError> {
    let model = &target.model;
    // Anthropic-native clients prepend a billing-attribution line to the
    // system prompt that only Anthropic's own API consumes. It varies per
    // request in some deployments and sits at the very front of the
    // prompt, so forwarding it to any other upstream misses that
    // provider's prompt cache on every turn. Dropped here, once, so both
    // the passthrough and the cross-provider branch below are covered —
    // and after the handler's guardrail scan, which reads the caller's
    // body as it was sent. Anthropic's own API instead gets the history
    // without the unsigned thinking blocks this gateway rendered from
    // another upstream's reasoning: it rejects any signature that does not
    // verify. Per target, so a fail-over between the two kinds of upstream
    // sends each the history it accepts.
    //
    // Claude on Bedrock or Vertex AI is both: it is not Anthropic's API, and
    // it verifies thinking signatures exactly as Anthropic's API does.
    let platform = crate::dispatch::anthropic_platform_bridge(&state.hub, snapshot, model);
    let body = if crate::dispatch::is_first_party_anthropic(snapshot, model) {
        aibp_provider_anthropic::strip_unsigned_thinking_blocks(body)
    } else if platform.is_some() {
        match aibp_provider_anthropic::strip_billing_header_attribution(body) {
            std::borrow::Cow::Borrowed(b) => {
                aibp_provider_anthropic::strip_unsigned_thinking_blocks(b)
            }
            std::borrow::Cow::Owned(b) => std::borrow::Cow::Owned(
                aibp_provider_anthropic::strip_unsigned_thinking_blocks(&b).into_owned(),
            ),
        }
    } else {
        aibp_provider_anthropic::strip_billing_header_attribution(body)
    };
    let speaks_anthropic = platform.is_some() || crate::dispatch::speaks_anthropic(snapshot, model);
    let (mapped, mapped_effort) = if speaks_anthropic {
        crate::effort_mapping::anthropic_native_request(body.as_ref(), model, true)
    } else {
        crate::effort_mapping::anthropic_request(body.as_ref(), model)
    };
    // One owned-or-borrowed body for this target: a rewrite either step
    // made is the copy the passthrough edits in place, rather than a copy
    // of a copy held across the upstream wait.
    let body = match mapped {
        std::borrow::Cow::Owned(mapped) => std::borrow::Cow::Owned(mapped),
        std::borrow::Cow::Borrowed(_) => body,
    };
    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;

    if !speaks_anthropic {
        return cross_provider_dispatch(
            state,
            snapshot,
            &body,
            mapped_effort,
            model,
            &target.id,
            timeouts,
            &pk_entry.value,
            &pk_entry.id,
            model_name,
            request_id,
            started,
            attempt_started,
            api_key_id,
            caller,
            resolved_chain,
            client,
            attempt,
            reservation,
            member_reservation,
            input_redactions,
            input_monitor_hits,
        )
        .await;
    }

    anthropic_passthrough_dispatch(
        state,
        snapshot,
        body,
        platform,
        model,
        &target.id,
        timeouts,
        &pk_entry.value,
        &pk_entry.id,
        model_name,
        request_id,
        started,
        attempt_started,
        api_key_id,
        caller,
        resolved_chain,
        client,
        attempt,
        reservation,
        member_reservation,
        input_redactions,
        input_monitor_hits,
    )
    .await
}

/// Anthropic-protocol input -> Anthropic upstream: byte-for-byte
/// passthrough to `{api_base}/v1/messages`. Adds the `x-api-key` +
/// `anthropic-version` headers, rewrites the request `model` to the
/// upstream id, and relays the SSE response frame-by-frame, restamping the
/// caller-facing `model` on `message_start` (see [`crate::model_echo`]).
#[allow(clippy::too_many_arguments)]
async fn anthropic_passthrough_dispatch(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    body: std::borrow::Cow<'_, Value>,
    // Set for Claude on a platform's own Messages routes
    // ([`crate::dispatch::anthropic_platform_bridge`]): the bridge sends the
    // body there and answers in the Anthropic wire, and everything after the
    // upstream answer is shared with Anthropic's own API.
    platform: Option<std::sync::Arc<dyn aibp_gateway::Bridge>>,
    model: &aibp_core::Model,
    model_id: &str,
    timeouts: crate::routing::TimeoutBudget,
    pk_value: &aibp_core::ProviderKey,
    pk_id: &str,
    model_name: &str,
    request_id: &str,
    started: Instant,
    // When THIS attempt began — see `dispatch_to_target`.
    attempt_started: Instant,
    api_key_id: &str,
    // The authenticated caller's metric identity, names included —
    // resolved once from the principal rather than looked up again.
    caller: &crate::request_metrics::Owned,
    resolved_chain: std::sync::Arc<aibp_guardrails::GuardrailChain>,
    client_ctx: &ClientContext,
    attempt: AttemptInfo,
    reservation: &mut Option<aibp_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (AIBP-Cloud#1087); folded
    // into `reservation` before the streaming take so the end-of-stream
    // guard covers the member's limits.
    member_reservation: &mut Option<aibp_ratelimit::MultiReservation>,
    input_redactions: crate::redact::RedactionCounts,
    input_monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
) -> Result<DispatchOutcome, ProxyError> {
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();

    // The outbound body exists only as its wire bytes past this block: they
    // are what reqwest holds for the upstream wait, next to the caller's
    // body the handler keeps for fail-over, so an owned `Value` copy alive
    // across the await would be a third copy of the whole request. Later
    // readers (content capture, token estimation) work from the bytes.
    // A structured-output request to a Claude family without native
    // structured output, on a platform's own route: the schema rides the
    // synthetic JSON tool in the native body, and the answer is only
    // complete once that call is, so the upstream leg does not stream. A
    // format with no object schema injects nothing and goes out as sent.
    let mut synthetic_json = false;
    let (body_bytes, is_stream, platform_body) = {
        let mut body = body.into_owned();
        if platform.is_some() && needs_synthetic_structured_output(&body, model) {
            synthetic_json = aibp_provider_anthropic::json_tool::inject(&mut body);
        }

        // Rewrite the `model` field to the upstream value.
        if let Some(m) = body.get_mut("model") {
            *m = Value::String(upstream_model.clone());
        }
        // A Gemini thought signature riding in a tool id is for Gemini only.
        if let Some(messages) = body.get_mut("messages") {
            aibp_gateway::tool_calls::strip_thought_signatures_in_body(messages);
        }

        // Apply the PK's `request.*` override block to the outbound
        // body. Mirrors the OpenAI dispatch path's `prepare_outbound_body`
        // in `crates/aibp-provider-openai/src/bridge.rs:317-323`. The
        // OpenAI bridge applies the same primitives via the Hub dispatch,
        // but the Anthropic-passthrough path bypasses the Hub and builds
        // the request directly here — without this block the override
        // pipeline silently no-ops on `/v1/messages` (issue #302 §5
        // contract; tracked as ai-gateway#335 for the gap-as-shipped).
        //
        // Apply order matches §5: renames → constraints → defaults. Each
        // primitive is a no-op when its configured map is empty.
        if let Some(r) = pk_value.request.as_ref() {
            aibp_provider_openai::overrides::apply_param_renames(&mut body, &r.param_renames);
            if let Some(constraints) = &r.param_constraints {
                aibp_provider_openai::overrides::apply_param_constraints(&mut body, constraints);
            }
            aibp_provider_openai::overrides::apply_default_body_fields(
                &mut body,
                &r.default_body_fields,
            );
        }
        // Check if the request wants streaming.
        let is_stream = body
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if synthetic_json && is_stream {
            body["stream"] = Value::Bool(false);
        }
        let bytes = crate::util::outbound_json(&body)?;
        // A platform bridge adapts the body itself, so it takes the value
        // rather than parsing the bytes back.
        (bytes, is_stream, platform.is_some().then_some(body))
    };
    let upstream_streams = is_stream && !synthetic_json;

    let wire_protocol = match &platform {
        Some(bridge) => bridge.wire_protocol(),
        None => aibp_core::Adapter::Anthropic.wire_protocol(),
    };
    let send_started = Instant::now();
    // least_busy: count this target as in-flight for the upstream call
    // (mirrors chat.rs). Non-streaming / error paths drop the guard at
    // function return; the streaming branch moves it into the
    // end-of-stream closure next to `stream_hold`, so the count stays
    // raised for the stream's full lifetime.
    let in_flight = state.runtime_status.begin_in_flight(model_id);
    // Streaming bounds the connect by the stream deadline (reqwest's
    // request-level timeout can't be used — it would cap the whole stream);
    // non-streaming relies on the request-level timeout set above.
    let connect_deadline = if is_stream { timeouts.stream } else { None };
    let answer = match &platform {
        None => {
            let api_key = crate::dispatch::require_api_key(pk_value, model)?;
            // Build the target URL. build_anthropic_url tolerates the rare case
            // where the customer mistakenly puts `/v1` in the Anthropic
            // api_base (the dashboard placeholder uses the OpenAI form, so
            // this is a copy-paste hazard).
            let url = aibp_gateway::url_cache::cached_endpoint_url(
                pk_id,
                "proxy/messages",
                // Every resolve_base_url_for input (#1017) via the shared constructor.
                &crate::dispatch::pk_surface_url_fingerprint(
                    pk_value,
                    aibp_core::ApiSurface::Messages,
                ),
                || {
                    let base = crate::dispatch::resolve_base_url_for(
                        pk_value,
                        aibp_core::ApiSurface::Messages,
                    )?;
                    Ok::<_, crate::error::ProxyError>(crate::dispatch::build_anthropic_url(
                        &base,
                        "/messages",
                    ))
                },
            )?;

            // Build the outbound HeaderMap explicitly so the PK's
            // `request.default_headers` / `request.forward_client_headers` can
            // inject operator-supplied and forwarded client headers via the
            // shared apply pipeline. The bridge-owned headers (x-api-key,
            // anthropic-version, content-type, x-aibp-request-id) are inserted
            // FIRST, which is what stops a `default_headers` entry clobbering
            // auth here (ai-gateway#337) — that merge is skip-if-present. Only a
            // header the operator explicitly forwards takes the credential slot.
            let mut headers = axum::http::HeaderMap::new();
            let api_key_hv = HeaderValue::from_str(api_key).map_err(|e| {
                ProxyError::Bridge(aibp_gateway::BridgeError::Config(format!(
                    "api key contains invalid header chars: {e}"
                )))
            })?;
            headers.insert(HeaderName::from_static("x-api-key"), api_key_hv);
            headers.insert(
                HeaderName::from_static("anthropic-version"),
                HeaderValue::from_static(ANTHROPIC_VERSION),
            );
            headers.insert(
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            let rid_hv = HeaderValue::from_str(request_id).map_err(|e| {
                ProxyError::Bridge(aibp_gateway::BridgeError::Config(format!(
                    "request_id contains invalid header chars: {e}"
                )))
            })?;
            headers.insert(HeaderName::from_static("x-aibp-request-id"), rid_hv);
            aibp_gateway::apply_request_headers(
                &mut headers,
                &crate::dispatch::upstream_header_ctx(pk_value, pk_id, model, model_id, client_ctx),
            );
            forward_client_anthropic_beta(&mut headers, client_ctx);

            let client = crate::http_client::client_for(pk_value.upstream_connection().as_ref());
            let mut req_builder = url
                .post_on(&client)
                .headers(headers)
                .body(body_bytes.clone());
            // #554: non-streaming gets the E2E request timeout via reqwest's
            // request-level timeout. Streaming must NOT use it (it would cap the
            // whole stream); the streaming branch below enforces the per-chunk
            // read timeout instead.
            if !is_stream {
                if let Some(d) = timeouts.request {
                    req_builder = req_builder.timeout(d);
                }
            }
            let upstream_resp = crate::stream_timeout::send_with_deadline(
                req_builder,
                connect_deadline,
                send_started,
            )
            .await
            .map_err(|be| {
                crate::cooldown::note_failure(
                    &state.runtime_status,
                    model_id,
                    model.cooldown.as_ref(),
                    be,
                )
            })
            .map_err(ProxyError::Bridge)?;

            let status = upstream_resp.status();

            if !status.is_success() {
                let err = aibp_provider_anthropic::map_http_error(status, upstream_resp).await;
                // Apply the cross-request cooldown contract to the
                // Anthropic-passthrough path too — without this, a 401 / 429 /
                // 5xx via /v1/messages would never mark the direct model and
                // subsequent requests would keep hitting the same broken
                // upstream. See `crate::cooldown` for the shared decision.
                if let Some((ttl, reason)) =
                    crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                {
                    state.runtime_status.mark_cooldown(model_id, ttl, reason);
                }
                return Err(ProxyError::Bridge(err));
            }
            Upstream::Http(upstream_resp)
        }
        Some(bridge) => {
            let mut ctx = crate::dispatch::bridge_ctx(
                request_id,
                model_id,
                std::sync::Arc::new(model.clone()),
                pk_id,
                std::sync::Arc::new(pk_value.clone()),
                Some(client_ctx),
            );
            if let Some(d) = if upstream_streams {
                timeouts.stream
            } else {
                timeouts.request
            } {
                ctx = ctx.with_deadline(d);
            }
            // Media downloads are bounded by the end-to-end budget, not the
            // chunk gap a streaming deadline is.
            if upstream_streams {
                ctx = ctx.with_non_streaming_deadline(timeouts.request);
            }
            let native = bridge
                .anthropic_messages(platform_body.unwrap_or_default(), &ctx)
                .await
                .map_err(|be| {
                    crate::cooldown::note_failure(
                        &state.runtime_status,
                        model_id,
                        model.cooldown.as_ref(),
                        be,
                    )
                })
                .map_err(ProxyError::Bridge)?;
            match native {
                aibp_gateway::NativeMessages::Json(mut message) if synthetic_json => {
                    aibp_provider_anthropic::json_tool::unwrap(&mut message);
                    if is_stream {
                        let frames = aibp_provider_anthropic::json_tool::into_sse_frames(&message);
                        Upstream::Native(aibp_gateway::NativeMessages::Stream(Box::pin(
                            futures::stream::iter(frames.into_iter().map(Ok)),
                        )))
                    } else {
                        Upstream::Native(aibp_gateway::NativeMessages::Json(message))
                    }
                }
                native => Upstream::Native(native),
            }
        }
    };

    // Update health trackers on success — both the display-name-keyed
    // observational signal AND the id-keyed runtime status that
    // routing filters consult. Without `mark_healthy` here, a target
    // that recovered via the Anthropic passthrough would stay in
    // `cooldown` on /admin/v1/models/status until its TTL naturally
    // expired (round-2 audit MEDIUM on PR #268).
    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);

    // The target model's own vendor id — same rule as the bridged path
    // and every other endpoint. The literal predates `apis`: it was
    // already wrong for `provider: "byo"` + `adapter: anthropic`, which
    // reports `byo` on /v1/chat/completions and reported `anthropic`
    // here, and a declared `messages` entry widens that to any vendor.
    let provider_label = model
        .provider
        .as_deref()
        .unwrap_or("unknown")
        .to_ascii_lowercase();

    // The relay branch follows what the upstream ACTUALLY sent, not the
    // request's `stream` flag — see `dispatch::upstream_body_is_sse`. A
    // JSON document answering `stream: true` takes the non-streaming
    // buffered scan+mask path below.
    //
    // That body needs its own deadline: the request-level timeout above was
    // deliberately NOT attached for a streaming request, and the per-chunk
    // read timeout lives on the SSE branch this response no longer takes,
    // so without one a stalled JSON body would be held with no bound at all.
    let buffered_body_deadline = if is_stream { timeouts.stream } else { None };
    let is_stream = match &answer {
        Upstream::Http(resp) => is_stream && crate::dispatch::upstream_body_is_sse(resp.headers()),
        Upstream::Native(native) => matches!(native, aibp_gateway::NativeMessages::Stream(_)),
    };

    if is_stream {
        // For SSE streaming: pass through the response body as a streaming
        // `text/event-stream` response.
        let (content_type, upstream_bytes) = answer.into_sse();
        // #554: enforce the per-chunk read timeout on the forwarded bytes.
        // When a `stream_timeout` is configured, peek the first byte so a
        // slow/erroring first token fails over (the caller loops to the next
        // target) before the 200 is committed; without one, forward directly
        // (pre-#554 behavior). A mid-stream stall truncates the forwarded
        // stream — there is no in-band error frame for an opaque passthrough.
        let stream_budget = timeouts.stream;
        let read_timeout = crate::stream_timeout::ReadTimeoutSignal::default();
        let wrapped: std::pin::Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>> =
            Box::pin(crate::stream_timeout::with_read_timeout_bytes_signalled(
                upstream_bytes,
                stream_budget,
                read_timeout.clone(),
            ));
        let body_stream: std::pin::Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>> =
            if timeouts.stream_configured {
                let mut wrapped = wrapped;
                let first_bytes = match wrapped.next().await {
                    Some(Ok(b)) => b,
                    Some(Err(e)) => {
                        let err = crate::dispatch::reqwest_error_to_bridge(&e, send_started);
                        if let Some((ttl, reason)) =
                            crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                        {
                            state.runtime_status.mark_cooldown(model_id, ttl, reason);
                        }
                        return Err(ProxyError::Bridge(err));
                    }
                    // Read timeout before the first byte (or an upstream that
                    // closed immediately): retryable stream-abort so the
                    // caller fails over.
                    None => {
                        let err = aibp_gateway::BridgeError::StreamAborted;
                        if let Some((ttl, reason)) =
                            crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                        {
                            state.runtime_status.mark_cooldown(model_id, ttl, reason);
                        }
                        return Err(ProxyError::Bridge(err));
                    }
                };
                Box::pin(
                    futures::stream::once(std::future::ready(Ok::<Bytes, reqwest::Error>(
                        first_bytes,
                    )))
                    .chain(wrapped),
                )
            } else {
                wrapped
            };

        // Issue #245: parity with the OpenAI streaming fix (#225 /
        // #196). Pre-fix this path forwarded raw bytes and emitted a
        // UsageEvent with `prompt_tokens=0 completion_tokens=0` —
        // every streaming /v1/messages request billed as zero. Wrap
        // the byte stream in an Anthropic-shape SSE parser that
        // side-channels the upstream `usage` block (input_tokens from
        // `message_start`, running output_tokens from `message_delta`)
        // while forwarding bytes verbatim, then fires
        // `emit_anthropic_usage_event` from a Drop guard so the event
        // ships even on client-disconnect mid-stream (same
        // CompleteOnDrop pattern as chat.rs::build_sse_stream).
        let state_c = state.clone();
        let request_id_c = request_id.to_string();
        let model_id_c = model_id.to_string();
        let api_key_id_c = api_key_id.to_string();
        let provider_c = provider_label.clone();
        let model_name_c = model_name.to_string();
        let provider_key_id_c = pk_id.to_string();
        let upstream_model_c = upstream_model.clone();
        let (metric_model, metric_upstream_model) =
            crate::usage_attr::metric_model_label_pair(snapshot, model_name, &upstream_model_c);
        let metric_caller = caller.clone();
        let metric_model = metric_model.into_owned();
        let metric_upstream_model = metric_upstream_model.into_owned();
        // #492: log the same client IP/UA on streamed responses.
        let client_ctx_c = client_ctx.clone();
        // Winning-attempt classification (#655) for the stream-end emit.
        let attempt_c = attempt.clone();

        // Applied guardrail set (#379), owned for the move into the
        // end-of-stream telemetry closure.
        let applied_guardrails_c = resolved_chain.applied().to_vec();
        // Same line, same reason: the chain itself does not survive into the
        // Drop-guard emit, so the audit handle is cloned here and read at
        // stream end — where the output-hook mask has just been recorded
        // (AIBP-Cloud#1330 / #1024).
        let audit_c = resolved_chain.audit_log();
        let stream_guardrail = if resolved_chain.is_empty() {
            None
        } else {
            Some(resolved_chain.clone())
        };
        // Content capture: prompt up front; the response is already assembled
        // into `usage.response_text` by the frame parser and preserved (not
        // taken) when `content_cap` is set. Both gated.
        let content_cap = content_capture_cap(
            snapshot
                .observability_exporters
                .entries()
                .iter()
                .map(|e| &e.value),
        );
        let captured_prompt_c = content_cap.map(|_| crate::util::outbound_text(&body_bytes));
        // #688: carry the rate-limit reservation into the end-of-stream guard.
        // The winning streaming attempt owns it now; the keys drive post-stream
        // TPM/TPD accounting and `into_stream_hold` keeps the concurrency slot(s)
        // until the stream ends (mirrors chat.rs). `take()` leaves the handler's
        // `reservation` as `None`, so it won't also `commit_tokens`.
        //
        // Fold this target's model-layer reservation in first (AIBP-Cloud#1087)
        // so the guard covers the member's limits too; `take()` leaves it `None`
        // for the same reason.
        if let Some(member) = member_reservation.take() {
            match reservation.as_mut() {
                Some(main) => main.merge(member),
                None => *reservation = Some(member),
            }
        }
        let post_stream_keys = reservation.as_ref().map(|r| r.keys()).unwrap_or_default();
        let stream_hold = reservation.take().map(|r| r.into_stream_hold());
        let limiter_c = std::sync::Arc::clone(&state.limiter);
        // Token-estimation fallback context (AIBP-Cloud#1074): the stream
        // owns the outbound request until an end-of-stream Drop, rebuilt
        // from its wire bytes now that the upstream has answered.
        // Tokenized only if the upstream never reports usage.
        let estimator = crate::token_estimate::Estimator::new(
            &upstream_model,
            crate::token_estimate::PromptInput::Anthropic(crate::util::outbound_value(&body_bytes)),
        );
        let parsed_stream = build_anthropic_passthrough_stream(
            body_stream,
            read_timeout,
            started,
            attempt_started,
            stream_guardrail,
            model_name.to_string(),
            content_cap,
            Some(estimator),
            move |usage| {
                // Streaming responses that got this far are 200 — the
                // !status.is_success() guard above returned early on
                // upstream errors.
                //
                // #688: apply the terminal token cost to TPM/TPD and release the
                // concurrency hold now the stream has ended. `add_tokens_post_stream`
                // is the sync analog of the reservation's async `commit_tokens`
                // (this end-of-stream closure can't await); dropping the hold frees
                // the concurrency slot(s) held for the stream's full lifetime.
                let streamed_tokens = total_tokens_with_cache(
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.cache_creation_tokens,
                    usage.cache_read_tokens,
                );
                for key in &post_stream_keys {
                    limiter_c.add_tokens_post_stream(key, streamed_tokens);
                }
                drop(stream_hold);
                // least_busy: stream over — this target is no longer
                // in-flight.
                drop(in_flight);

                let metrics = AnthropicUsageMetrics {
                    prompt_tokens: usage.prompt_tokens,
                    completion_tokens: usage.completion_tokens,
                    // Anthropic upstream: the cache hit arrives as
                    // `cache_read_input_tokens`, never the OpenAI-shape subset.
                    cached_prompt_tokens: 0,
                    cache_write_tokens: None,
                    modality: Default::default(),
                    cache_creation_ttl: usage.cache_creation_ttl,
                    cache_creation_tokens: usage.cache_creation_tokens,
                    cache_read_tokens: usage.cache_read_tokens,
                    reasoning_tokens: 0,
                    upstream_total_tokens: 0,
                    reasoning_folded_into_completion: 0,
                    usage_estimated: usage.usage_estimated,
                    provider_request_id: usage.provider_request_id,
                    provider_model_version: usage.provider_model_version,
                    service_tier: usage.service_tier,
                    finish_reason: usage.finish_reason,
                    upstream_ttft_ms: usage.upstream_ttft_ms,
                    downstream_latency_ms: usage.downstream_latency_ms,
                };
                let attempt_elapsed = attempt_started.elapsed();
                let terminal_status = anthropic_stream_status(
                    usage.reached_end,
                    usage.guardrail_blocked,
                    usage.failure.as_ref(),
                );
                let snap_c = state_c.snapshot.load();
                let pk_c = crate::usage_attr::ResolvedPk::resolve(&snap_c, &provider_key_id_c);
                // A stream can outlive several config generations, so the
                // end-of-stream emit reads a FRESH snapshot rather than the
                // one the request started on (#941).
                emit_anthropic_usage_event(
                    &state_c,
                    &snap_c,
                    &pk_c,
                    wire_protocol,
                    &request_id_c,
                    &model_id_c,
                    &api_key_id_c,
                    &provider_c,
                    &model_name_c,
                    &metric_model,
                    &metric_upstream_model,
                    metric_caller.as_caller(),
                    // A stream the consumer abandoned mid-flight is reported
                    // as 499, matching LiteLLM. The upstream work still
                    // happened, so the event is emitted either way — only
                    // its outcome differs.
                    //
                    // A guardrail refusal is not an abandonment, whatever
                    // `reached_end` says: the hold-back-overflow arm returns
                    // mid-stream, so the flag is the only thing that tells
                    // "the gateway ended this" from "the caller went away".
                    // chat.rs reaches 200 here by `break`ing to its
                    // end-of-upstream marker instead; same answer, and this
                    // way `reached_end` keeps meaning what it says
                    // (AIBP-Cloud#1428).
                    //
                    // An upstream failure after the headers — a transport
                    // error, a read timeout, an in-band `error` event — is
                    // recorded as that failure's status and error.
                    terminal_status,
                    // Attempt-scoped: any failed attempt before this one
                    // emitted its own event.
                    attempt_elapsed,
                    metrics,
                    &client_ctx_c,
                    anthropic_stream_attempt(
                        &attempt_c,
                        usage.guardrail_blocked,
                        usage.refusal.as_ref(),
                        usage.failure.as_ref(),
                    ),
                    usage.guardrail_blocked,
                    applied_guardrails_c.clone(),
                    // #932: input-side mask counts captured before dispatch,
                    // merged with the hold-back release's output-side counts.
                    {
                        let mut merged = input_redactions.clone();
                        crate::redact::merge_counts(&mut merged, usage.redacted_entity_counts);
                        merged
                    },
                    {
                        let mut merged = input_monitor_hits.clone();
                        merged.extend(usage.monitor_hits);
                        merged
                    },
                    // Prompt captured up front; response assembled by the frame
                    // parser into `usage.response_text`. Both gated on the cap.
                    match (&captured_prompt_c, content_cap) {
                        (Some(prompt), Some(cap)) => Some(CapturedContent::new(
                            prompt,
                            &usage.response_text,
                            cap as usize,
                        )),
                        _ => None,
                    },
                    // Drop-guard emit at stream end = the request's end.
                    /* terminal */
                    true,
                    /* dispatched */ true,
                    &audit_c,
                );
            },
        );

        let mut response = axum::response::Response::new(axum::body::Body::from_stream(
            crate::sse_keepalive::with_heartbeat(parsed_stream, crate::sse_keepalive::interval()),
        ));

        // Copy content-type from upstream (should be text/event-stream).
        response
            .headers_mut()
            .insert(axum::http::header::CONTENT_TYPE, content_type);
        // Set cache-control to no-cache for SSE.
        response.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        // Expose the request-id header.
        if let Ok(hv) = HeaderValue::from_str(request_id) {
            response
                .headers_mut()
                .insert(HeaderName::from_static("x-aibp-request-id"), hv);
        }

        // `usage_handled_by_stream: true` — the Drop guard inside
        // `build_anthropic_passthrough_stream` owns the UsageEvent
        // emission, so the top-level handler must NOT double-emit.
        // `metrics` here is unused on this path (the stream computes
        // the real counts at end-of-stream).
        Ok(DispatchOutcome {
            response,
            provider_label,
            upstream_protocol: wire_protocol,
            provider_key_id: pk_id.to_string(),
            upstream_model: upstream_model.clone(),
            metrics: AnthropicUsageMetrics::default(),
            usage_handled_by_stream: true,
            routing: RoutingTelemetry::default(),
            // Streaming content capture lands in C3b.
            captured_content: None,
            // Streaming: the end-of-stream closure owns the counts.
            output_redactions: crate::redact::RedactionCounts::new(),
            output_monitor_hits: Vec::new(),
        })
    } else {
        // Non-streaming: deserialise and re-serialise as JSON. Decode
        // failures cool down the target — a body the bridge can't
        // parse is a real upstream problem worth taking out of
        // rotation, not a caller bug.
        let mut json_body: Value = answer
            .into_json(buffered_body_deadline)
            .await
