//! `POST /v1/responses` — OpenAI Responses API pass-through.
//!
//! The Responses API is an OpenAI-specific endpoint that lets callers
//! interact with the stateful responses surface (`gpt-4o` + tools). The
//! gateway proxies it transparently:
//!
//! 1. Authenticate and authorise the API key + model.
//! 2. Validate the model is an OpenAI provider.
//! 3. Rewrite the `model` field to the upstream model name.
//! 4. Relay the reply — streaming SSE and non-streaming JSON both work.
//!    The body is the upstream's own, byte for byte, except the
//!    caller-facing `model` name (see [`crate::model_echo`]).
//!
//! Only OpenAI models support this endpoint. Non-OpenAI models receive a
//! 400 with an explanatory message.

use aibp_gateway::{ChatFormat, ChatMessage, Role};
use aibp_obs::{
    content_capture_cap, AccessLog, CapturedContent, LatencyLabels, UsageEvent, UsageLabels,
};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use serde_json::Value;
use std::sync::Arc;
use std::time::{Duration, Instant};
use uuid::Uuid;

use crate::attempt::{
    attempt_error_from_proxy, attempt_reached_upstream, ms_since, AttemptInfo, AttemptRecord,
    RoutingTelemetry,
};
use crate::auth::AuthenticatedKey;
use crate::chat::sanitize_tag;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::guardrail_stream::{synth_chat_response, EosOutputScan};
use crate::state::ProxyState;
use crate::usage_attr::{total_tokens_with_cache, ResolvedPk};

/// Per-request payload from a successful dispatch — carries the
/// response + provider label + the bits of usage data needed for
/// UsageEvent emission (#404). On the verbatim streaming path the
/// emission is owned by the response stream's Drop guard (#808), so
/// `usage = None` here and `usage_handled_by_stream = true` tells the
/// handler not to double-emit.
struct ResponseDispatchSuccess {
    response: Response,
    provider: String,
    /// Set on the non-streaming 2xx path and the buffered output-guardrail
    /// path (both parse the full body here). `None` on the verbatim
    /// streaming path, where the stream's Drop guard emits the UsageEvent
    /// from the terminal SSE event instead (#808).
    usage: Option<ResponseUsage>,
    /// UUID of the resolved Model row — needed for UsageEvent
    /// `model_id` field. Always present on success.
    model_id: String,
    /// UUID of the resolved ProviderKey for the winning target — feeds the
    /// per-PK telemetry attribution tags (provider_kind / branded_provider /
    /// pk_label / …) on the emitted UsageEvent (AIBP-Cloud#867). Empty when
    /// the target carried no provider_key_id.
    provider_key_id: String,
    /// The provider-side model name the winning attempt actually called,
    /// for the `upstream_model` metric label (AIBP-Cloud#1234). Same value
    /// chat + messages report, so a query can group all three endpoints by
    /// the model the provider was billed for rather than the alias.
    upstream_model: String,
    /// Per-attempt routing telemetry (#655): the failed attempts that
    /// preceded the winner plus the winning attempt itself.
    routing: RoutingTelemetry,
    /// #543: set when an OUTPUT guardrail blocked this response. The
    /// upstream already billed, so this is returned as a "success" carrying
    /// the billed `usage` + a 422 body, and the emitted UsageEvent is marked
    /// `guardrail_blocked` so the dashboard's Blocked tab + budget ledger see
    /// it (silently zeroing the tokens would underreport spend the operator
    /// paid the provider for).
    guardrail_blocked: bool,
    /// The refusal's own text, from [`crate::attempt::gateway_error_message`],
    /// so the usage event names the block the way an input refusal does.
    /// Empty when nothing was blocked.
    guardrail_block_message: String,
    /// `true` on the verbatim streaming path: the response stream's Drop
    /// guard owns the UsageEvent emit (parsed from the terminal SSE event),
    /// so the top-level handler must NOT emit the winner event again (#808).
    usage_handled_by_stream: bool,
    /// Captured request/response content for content-capturing exporters
    /// (AIBP-Cloud#947). `Some` only when an enabled exporter opted into
    /// `content_mode = full`; threaded to `fan_out` via the handler's emit,
    /// never to the CP sink. `None` on the streaming paths, whose
    /// end-of-stream emit owns the capture.
    captured_content: Option<CapturedContent>,
    /// Per-detector PII mask counts applied to the response body (#932),
    /// non-streaming + buffered paths. Merged with the input-side counts by
    /// the handler before the terminal emit. Empty on the live streaming
    /// paths — their end-of-stream closures own the output-side counts.
    output_redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations on the response side
    /// (AIBP-Cloud#562), same lifecycle as `output_redactions`.
    output_monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
}

/// Dispatch error carrying the per-attempt telemetry accumulated before
/// the request ultimately failed (#655). Mirrors `chat::DispatchFailure`.
struct ResponsesDispatchError {
    err: ProxyError,
    routing: RoutingTelemetry,
}

impl From<ProxyError> for ResponsesDispatchError {
    /// Pre-attempt `?` failures (model-not-found, auth, budget) carry no
    /// recorded attempts.
    fn from(err: ProxyError) -> Self {
        Self {
            err,
            routing: RoutingTelemetry::default(),
        }
    }
}

/// Subset of the OpenAI Responses-API `usage` block the gateway
/// surfaces for telemetry (plus the two Anthropic cache counters carried
/// only on the #825 cross-provider bridge path). Other fields (`total_tokens`,
/// `output_tokens_details.audio_tokens`, etc.) are intentionally
/// dropped here — cp-api's `dpmgr_usage_events` table records only
/// the ones below.
#[derive(Default, Clone)]
struct ResponseUsage {
    /// `true` once the upstream stream reached EOF, i.e. the response was
    /// delivered in full. Stays `false` when the consumer went away first,
    /// which is what the telemetry closure turns into `499`.
    ///
    /// Set at upstream EOF rather than after the end-of-stream guardrail
    /// scan: SDK clients routinely close right after the terminal frame and
    /// drop this generator at that await, and such a request was delivered
    /// in full — marking it later would report it as abandoned.
    reached_end: bool,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// True when any token counter was filled by the local estimator
    /// because the upstream reported no usage (AIBP-Cloud#1074).
    usage_estimated: bool,
    /// o1/o3/GPT-5 class models surface reasoning tokens as a
    /// subset of `completion_tokens` via
    /// `usage.output_tokens_details.reasoning_tokens`. Zero for
    /// models that don't expose this.
    reasoning_tokens: u32,
    /// OpenAI prompt-cache hit count, subset of `prompt_tokens`,
    /// surfaced via `usage.input_tokens_details.cached_tokens`.
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aibp_gateway::ModalityTokens,
    cache_creation_ttl: aibp_gateway::CacheCreationTtl,
    /// Anthropic `cache_creation_input_tokens` (cache write). Always 0 on
    /// the verbatim OpenAI path; carried for the cross-provider bridge
    /// path (#825) so an Anthropic-backed /v1/responses call bills cache
    /// writes the same way /v1/messages does.
    cache_creation_tokens: u32,
    /// Anthropic `cache_read_input_tokens` (cache read). Always 0 on the
    /// verbatim OpenAI path (OpenAI surfaces cache hits via
    /// `cached_prompt_tokens` instead).
    cache_read_tokens: u32,
    /// The upstream's own `usage.total_tokens` (0 = not reported); see
    /// `UsageStats::upstream_total_tokens`.
    upstream_total_tokens: u32,
    /// See `UsageStats::reasoning_folded_into_completion`. Always 0 on the
    /// verbatim path.
    reasoning_folded_into_completion: u32,
    /// Attempt-scoped time to the upstream's first streamed frame, whatever
    /// its type (`response.created` included) — see
    /// `UsageEvent::upstream_ttft_ms`. 0 on the non-streaming paths. Before
    /// this existed `/v1/responses` reported no TTFT at all, so codex-class
    /// clients showed blank.
    upstream_ttft_ms: u32,
    /// Request-scoped time until the caller got its first response bytes.
    /// 0 until the stream forwards something (or the handler stamps it on
    /// the non-streaming paths).
    downstream_latency_ms: u32,
    /// Responses-API response object `id` (`resp_…`), or the bridged
    /// upstream's own id on the #825 cross-provider path. Empty when the
    /// upstream returned no id (AIBP-Cloud#1289).
    provider_request_id: String,
    /// The tier the upstream reported serving on: the Response object's
    /// `service_tier`, or the bridged upstream's on the #825 path.
    service_tier: Option<String>,
    /// The upstream failure that ended a stream after its `200` went out.
    /// `None` on the non-streaming paths, whose failures never get this far.
    failure: Option<crate::attempt::StreamFailure>,
}

pub async fn responses(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Result-wrapped so an extractor-layer 413 maps to the OpenAI
    // envelope — see completions.rs.
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = Instant::now();
    let Json(mut body) = match body {
        Ok(json) => json,
        // Answer through `reject` — see completions.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/responses",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    // Before anything reads the body: no gateway context tag may reach a
    // guardrail, a log, or an upstream.
    let affinity = crate::responses_affinity::ContextAffinity::unwrap_request(&mut body);
    let request_id = client.request_id.clone();
    crate::span_facts::note_request(
        &client,
        body.as_object()
            .map(aibp_obs::GenAiRequestParams::from_openai_responses),
    );
    let api_key_id = auth.entry.id.clone();

    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    // Read once here rather than off `body` at each terminal emit: dispatch
    // never rewrites the field, and the failure paths must label the request
    // with what the caller asked for.
    let stream_requested = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Filled by `dispatch` with per-detector PII mask counts (#932); attached
    // to the terminal usage event on both the success and failure paths.
    let mut redaction_counts = crate::redact::RedactionCounts::new();
    // Filled by `dispatch` with monitor-mode guardrail observations
    // (AIBP-Cloud#562), same lifecycle as `redaction_counts`.
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    // Filled by `dispatch` at chain resolution with the request's
    // ENFORCE-mode audit handle (AIBP-Cloud#1330 / #1024), same lifecycle
    // again — read back by whichever emit below is the terminal one.
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.snapshot.load();
    match dispatch(
        &state,
        &snapshot,
        &auth,
        &mut body,
        &affinity,
        &request_id,
        started,
        &client,
        &mut redaction_counts,
        &mut monitor_hits,
        &mut audit,
    )
    .await
    {
        Ok(success) => {
            // #932: fold the non-streaming response-side mask counts into
            // the per-request total before the terminal emit below.
            crate::redact::merge_counts(&mut redaction_counts, success.output_redactions.clone());
            monitor_hits.extend(success.output_monitor_hits.clone());
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            // A held-back stream the upstream failed in-band goes out as a
            // 200 carrying the failure, and its usage event records the
            // failure's status (below). The request metrics record the same
            // outcome; a guardrail refusal keeps its own status.
            let terminal_status = success
                .usage
                .as_ref()
                .and_then(|u| u.failure.as_ref())
                .filter(|_| !success.guardrail_blocked)
                .map_or(status, |f| f.status);
            // ONE ProviderKey lookup for both the metric emit and the
            // winner's usage event below (#941).
            let pk = ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            let request_upstream = crate::request_metrics::Upstream {
                provider: &success.provider,
                model: &model_name,
                upstream_model: &success.upstream_model,
                pk: pk.labels(),
                stream: stream_requested,
                is_fallback: success.routing.fallback_count() > 0,
            };
            // See the note in `messages.rs`: the flag alone is not "the
            // response is a stream".
            if stream_requested && success.usage_handled_by_stream {
                // A streamed response has no outcome yet: the head exists, nothing
                // has been delivered, and whether the caller reads it to the end
                // or walks away is minutes from being known. Park the line and
                // let whichever terminal emitter ends the request write it, with
                // that emitter's status, tokens and message (AIBP-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/responses",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &model_name)
                    .with_routing(&success.routing),
                    crate::request_metrics::PendingRequestMetrics::at_stream_end(
                        &state,
                        "/v1/responses",
                        crate::request_metrics::Caller::new(&auth),
                        request_upstream,
                        started,
                    ),
                );
            } else {
                emit_access_log(
                    &model_name,
                    &success.provider,
                    &api_key_id,
                    status,
                    elapsed,
                    &request_id,
                    success
                        .usage
                        .as_ref()
                        .map(|u| u.provider_request_id.as_str()),
                    &success.routing,
                    None,
                );
                crate::request_metrics::record(
                    &state,
                    "/v1/responses",
                    crate::request_metrics::Caller::new(&auth),
                    request_upstream,
                    terminal_status,
                    elapsed,
                );
            }
            // Per #655: one zero-token UsageEvent per failed attempt that
            // preceded the winner (non-streaming failover).
            emit_failed_attempts(
                &state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.routing,
                // The winner's success event carries the content.
                /* content_for_last */
                None,
                // The winner's event carries the terminal spans.
                /* terminal_last */
                false,
                // These are the attempts a WINNER superseded — the request
                // was served, so no guardrail refused it.
                /* guardrail_blocked */
                false,
                &audit,
            );
            // Issue #404: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs analytics see /v1/responses
            // spend. Pre-#404 the responses handler dropped the event
            // entirely — every o1/o3/GPT-5 traffic via Responses API
            // was invisible to budget enforcement and billing
            // reconciliation.
            //
            // #808: the verbatim streaming path can't extract usage
            // synchronously here (the SSE bytes are consumed by the client
            // after this handler returns), so its UsageEvent is emitted from
            // the response stream's Drop guard, which parses the terminal
            // `response.completed` event. `usage_handled_by_stream` guards
            // against a double-emit; `usage` is `None` on that path.
            if !success.usage_handled_by_stream {
                if let Some(mut usage) = success.usage {
                    // Non-streaming: the caller waited for the complete
                    // response, which is exactly the request clock. Streamed
                    // responses stamp this from inside the stream and never
                    // reach this branch (`usage` is None there).
                    usage.downstream_latency_ms = crate::attempt::measured_ms(elapsed);
                    // Winning-attempt classification (#655). Direct models
                    // have no recorded attempt → AttemptInfo defaults.
                    let winner = success.routing.winner();
                    let mut attempt = winner.map(AttemptInfo::from_record).unwrap_or_default();
                    // A held-back stream the upstream failed in-band went out
                    // as a 200 carrying the failure; the usage records the
                    // failure, as the live relay does. A guardrail refusal
                    // keeps its own status.
                    let failure = usage
                        .failure
                        .as_ref()
                        .filter(|_| !success.guardrail_blocked);
                    let usage_status = match failure {
                        Some(f) => {
                            f.apply_to(&mut attempt);
                            f.status
                        }
                        None => status,
                    };
                    // An output guardrail's refusal names itself like an
                    // input refusal does.
                    if success.guardrail_blocked {
                        attempt.error_class = crate::attempt::GUARDRAIL_BLOCK_CLASS.to_string();
                        attempt.error_message = success.guardrail_block_message.clone();
                    }
                    // `latency_ms` is scoped to the winning attempt — the
                    // failed ones before it emitted their own events, so
                    // `elapsed` would double-count them. Access log keeps the
                    // request-level total.
                    let winner_latency = winner
                        .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                        .unwrap_or(elapsed);
                    emit_usage_event(
                        &state,
                        &snapshot,
                        &pk,
                        &request_id,
                        &success.model_id,
                        &model_name,
                        &model_name,
                        crate::request_metrics::Caller::new(&auth),
                        &success.provider,
                        &success.upstream_model,
                        usage_status,
                        winner_latency,
                        &usage,
                        &client,
                        attempt,
                        success.guardrail_blocked,
                        redaction_counts.clone(),
                        monitor_hits.clone(),
                        success.captured_content.as_ref(),
                        /* terminal */ true,
                        /* dispatched */ true,
                        &audit,
                    );
                }
            }
            success.response
        }
        Err(ResponsesDispatchError { err, routing }) => {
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
            // The failed request counts on the detailed families too, so a
            // success rate over /v1/responses has the failures in its
            // denominator.
            // AIBP-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/responses",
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
            emit_failed_attempts(
                &state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &routing,
                content_for_last,
                // All-failed: the last failed attempt is the terminal
                // emission; the pre-dispatch branch below covers empty.
                /* terminal_last */
                !routing.attempts.is_empty(),
                guardrail_blocked,
                &audit,
            );
            // Pre-dispatch failure (model-not-found, auth, budget) records no
            // attempts — emit a single terminal event carrying the failure
            // class. `model_id` is the addressed model's own id when it is a
            // direct model, empty for a group (no target was selected) or a
            // name that never resolved. When attempts were recorded, each
            // was already emitted.
            if routing.attempts.is_empty() {
                emit_zero_token_event(
                    &state,
                    &snapshot,
                    &request_id,
                    &crate::attribution::unattempted_model_id(&model_name),
                    &model_name,
                    &api_key_id,
                    // Pre-dispatch failure resolved no provider key → wire NULL.
                    "",
                    status,
                    elapsed,
                    &client,
                    AttemptInfo {
                        kind: "initial".to_string(),
                        error_class: crate::attempt::error_class(&err).to_string(),
                        error_message: crate::attempt::gateway_error_message(&err),
                        ..Default::default()
                    },
                    guardrail_blocked,
                    // Input masking may have fired before the failure.
                    redaction_counts.clone(),
                    monitor_hits.clone(),
                    failure_content.take(),
                    /* terminal */ true,
                    // Pre-dispatch failure: no upstream contacted.
                    /* dispatched */
                    false,
                    &audit,
                );
            }
            err.into_response()
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    auth: &AuthenticatedKey,
    // `&mut` so mask-action PII guardrails (#932) can rewrite the request
    // text in place before it reaches the upstream.
    body: &mut Value,
    // The context tags `responses` removed from `body`.
    affinity: &crate::responses_affinity::ContextAffinity,
    request_id: &str,
    // Request-scoped clock + downstream client attribution, threaded so the
    // streaming path's Drop guard can stamp latency + client IP/UA on the
    // end-of-stream UsageEvent it emits (#808).
    started: Instant,
    client: &ClientContext,
    // Out-param: per-detector PII mask counts (#932). Input-side counts land
    // here as soon as the request is rewritten; the non-streaming output side
    // arrives via `ResponseDispatchSuccess::output_redactions`; streaming
    // output counts travel via the stream completion instead.
    redactions_out: &mut crate::redact::RedactionCounts,
    // Out-param: monitor-mode guardrail observations (AIBP-Cloud#562),
    // same lifecycle as `redactions_out`.
    monitor_hits_out: &mut Vec<aibp_core::GuardrailMonitorHit>,
    // Out-param: the request's ENFORCE-mode audit handle, cloned off the
    // resolved chain (AIBP-Cloud#1330). Handed back rather than read here
    // because the terminal event is built by the caller — and, on the
    // streaming paths, from a closure that runs after both frames are gone.
    audit_out: &mut crate::usage_attr::GuardrailAudit,
) -> Result<ResponseDispatchSuccess, ResponsesDispatchError> {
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

    // #719: /v1/responses must run input guardrails like /v1/chat/completions
    // and /v1/messages. Before this, user input reached the upstream without
    // any configured content/DLP check, so a content block enforced on the
    // chat surface was bypassable simply by calling /v1/responses (the same
    // violent input that 422s on chat returned 200 with the content echoed
    // here). Translate the Responses-API body into the internal ChatFormat
    // and run the resolved input guardrail chain; a Block short-circuits
    // before dispatch. (Input Bypass is not applied to the outgoing
    // Responses body — only Block is enforced, matching /v1/messages.)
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
    // Arc so the chain can be cloned into the cross-provider streaming
    // response body (which outlives this handler) for end-of-stream output
    // guardrails (#825), mirroring /v1/messages.
    let resolved_chain = Arc::new(state.guardrail_index.resolve(&guardrail_ctx));
    *audit_out = resolved_chain.audit_log();
    if !resolved_chain.is_empty() {
        let chat = responses_input_to_chat(&model_name, body);
        let (verdict, hits) = aibp_guardrails::Guardrail::check_input_non_segment_observed(
            resolved_chain.as_ref(),
            &chat,
        )
        .await;
        monitor_hits_out.extend(hits);
        // Segment pass: one Bedrock call over the body's text slots; an
        // ANONYMIZE disposition writes the masked text back into the
        // Responses body (#932 bedrock follow-up).
        let verdict = crate::redact::moderate_body(
            resolved_chain.as_ref(),
            crate::redact::Direction::Input,
            Some(model_name.as_str()),
            verdict,
            redactions_out,
            monitor_hits_out,
            |g| crate::redact::redact_responses_request(g, body),
        )
        .await;
        if let aibp_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // Per #153 the matched-pattern detail stays in ops logs only; the
            // wire envelope names only the guardrail that fired (#519 B.4b)
            // so callers can't enumerate the blocklist by probing error
            // responses.
            // AIBP-Cloud#1013: mask before returning so the failure
            // content capture exports post-mask text (see chat.rs).
            crate::redact::merge_counts(
                redactions_out,
                crate::redact::redact_responses_request(resolved_chain.as_ref(), body),
            );
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %model_name,
                reason = %reason,
                "guardrail blocked /v1/responses request",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            )
            .into());
        }
        // #932: mask-action PII rules rewrite the Responses body in place
        // AFTER the block check passes — both the verbatim passthrough and
        // the cross-provider bridge forward from this body.
        crate::redact::merge_counts(
            redactions_out,
            crate::redact::redact_responses_request(resolved_chain.as_ref(), body),
        );
    }

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    // `Option` so the winning streaming attempt can `take()` the reservation
    // and carry it into the end-of-stream guard (#688); non-streaming / failed
    // attempts leave it in place for the post-dispatch commit or a retry.
    let mut reservation =
        Some(crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?);

    // Resolve the attempt list (routing-aware). A Model Group walks its
    // targets in order; a direct model resolves to itself (#471). Those
    // targets whose Provider Key serves `/v1/responses` natively take the
    // verbatim passthrough; every other target is bridged through ChatFormat
    // (#825), so a group can mix and fail over across both kinds.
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
            context_origin: affinity.origin(),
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
    // Walk the targets, failing over on a retryable failure. Streaming and
    // non-streaming share this loop: the per-target dispatch branches
    // internally and, for streaming, only returns Ok once the first chunk
    // has arrived under `stream_timeout` (#554) — so the 200 is committed to
    // exactly one target and a slow first chunk fails over.
    let mut last_err: Option<ProxyError> = None;
    'targets: for (target_idx, target) in attempt_models.iter().enumerate() {
        // Resolved ProviderKey UUID for this target — feeds the per-PK
        // telemetry attribution tags on the emitted UsageEvent
        // (AIBP-Cloud#867). Recorded on the AttemptRecord (success + failure)
        // so both the winner and each failed-attempt event can attribute it.
        let pk_id = target.model.provider_key_id.clone().unwrap_or_default();
        // Same-target retries before failing over, honoured exactly like
        // chat.rs / messages.rs (#641) and resolved per target so a direct
        // model gets a budget too.
        let budget = crate::routing::effective_retries(
            &target.model,
            crate::routing::group_retries_of(&model_entry.value),
            state.default_retries,
            target_idx + 1 < attempt_models.len(),
        );
        // Deadlines resolved target → group → deployment default, next to
        // the retry budget so the two knobs stay in lockstep.
        let timeouts = crate::routing::effective_timeouts(
            &target.model,
            Some(&model_entry.value),
            state.default_timeouts,
        );
        // A group target that cannot read some tagged ciphertext gets the
        // request without it, rather than a certain 400. Built once per
        // target: every same-target retry sends the same body.
        let stripped_body = is_routing_request
            .then(|| {
                affinity.body_for_target(
                    snapshot,
                    body,
                    &target.id,
                    target.model.provider_key_id.as_deref(),
                )
            })
            .flatten();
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
            let attempt_started = Instant::now();
            // Winning-attempt classification (#655) for the streaming path's
            // end-of-stream UsageEvent. The non-streaming / buffered paths emit
            // from the handler and ignore it.
            let attempt = AttemptInfo {
                index: idx,
                kind: kind.to_string(),
                model: target_model.clone(),
                ..Default::default()
            };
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
            let attempt_body = stripped_body.as_ref().unwrap_or(body);
            let mark = affinity.response_mark(is_routing_request.then_some(target.id.as_str()));
            let result = if crate::dispatch::serves_natively(
                snapshot,
                &target.model,
                aibp_core::ApiSurface::Responses,
            ) {
                responses_to_target(
                    state,
                    snapshot,
                    attempt_body,
                    mark,
                    &target.model,
                    &target.id,
                    timeouts,
                    request_id,
                    resolved_chain.clone(),
                    started,
                    attempt_started,
                    &model_name,
                    &auth.entry.id,
                    client,
                    attempt,
                    &mut reservation,
                    &mut member_reservation,
                    redactions_out.clone(),
                    monitor_hits_out.clone(),
                )
                .await
            } else {
                responses_cross_provider_to_target(
                    state,
                    snapshot,
                    attempt_body,
                    mark,
                    &target.model,
                    &target.id,
                    timeouts,
                    request_id,
                    resolved_chain.clone(),
                    started,
                    attempt_started,
                    &model_name,
                    &auth.entry.id,
                    client,
                    attempt,
                    &mut reservation,
                    &mut member_reservation,
                    redactions_out.clone(),
                    monitor_hits_out.clone(),
                )
                .await
            };
            match result {
                Ok(mut success) => {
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
                            provider_key_id: pk_id.clone(),
                            status: success.response.status().as_u16(),
                            success: true,
                            error_class: String::new(),
                            error_message: String::new(),
                            latency_ms,
                            dispatched: true,
                        },
                    );
                    success.routing = routing;
                    // #911 [21]: commit the reserved layers with the actual
                    // token cost so TPM/TPD is enforced for /v1/responses like
                    // chat + embeddings. The buffered / non-streaming paths
                    // carry `usage` here and commit now; the streaming path
                    // already `take()`-d the reservation into its end-of-stream
                    // guard (#688), so `reservation` is `None` and this is
                    // skipped.
                    if !success.usage_handled_by_stream {
                        if let Some(mut r) = reservation.take() {
                            // Fold this target's model-layer reservation in
                            // (AIBP-Cloud#1087) so one commit bills the
                            // member's TPM/TPD too. Already `None` when the
                            // streaming path folded it into the guard.
                            if let Some(member) = member_reservation.take() {
                                r.merge(member);
                            }
                            let total = success
                                .usage
                                .as_ref()
                                .map(|u| {
                                    total_tokens_with_cache(
                                        u.prompt_tokens,
                                        u.completion_tokens,
                                        u.cache_creation_tokens,
                                        u.cache_read_tokens,
                                    )
                                })
                                .unwrap_or(0);
                            r.commit_tokens(total).await;
                        }
                    }
                    return Ok(success);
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
                    // Non-retryable → stop entirely. Retryable → re-hit the
                    // same target until `retries` is exhausted, then fall over
                    // to the next target (the outer loop advances).
                    if !retryable {
                        break 'targets;
                    }
                    if attempt_idx == budget.attempts || !budget_covers {
                        break;
                    }
                }
            }
        }
    }

    Err(ResponsesDispatchError {
        err: last_err.unwrap_or(ProxyError::ProviderUnavailable),
        routing,
    })
}

/// Translate a `/v1/responses` request body into the internal
/// [`ChatFormat`] so the input guardrail chain can scan the
/// user-supplied content (#719). Only scannable text matters here — this
/// is **not** a faithful Responses→Chat transform and is never sent
/// upstream; the original `body` is forwarded verbatim.
///
/// The Responses-API `input` field is either a bare string or an array of
/// input items; a message item is `{role, content}` whose `content` is a
/// string or an array of typed parts (`input_text` / `output_text` /
/// `text`). The optional top-level `instructions` maps to a system
/// message. Roles are preserved so the guardrail's user-vs-all message
/// selection behaves the same as on /v1/chat/completions.
/// <https://platform.openai.com/docs/api-reference/responses/create>
fn responses_input_to_chat(model: &str, body: &Value) -> ChatFormat {
    let mut messages = Vec::new();

    if let Some(instructions) = body.get("instructions").and_then(|v| v.as_str()) {
        if !instructions.is_empty() {
            messages.push(ChatMessage::system(instructions.to_string()));
        }
    }

    match body.get("input") {
        Some(Value::String(text)) => {
            if !text.is_empty() {
                messages.push(ChatMessage::user(text.clone()));
            }
        }
        Some(Value::Array(items)) => {
            for item in items {
                // A bare-string array element is treated as user text; an
                // object element is a message whose role we preserve.
                //
                // EVERY item becomes a message, including one that carries
                // no readable text. That is what keeps this view aligned
                // one-to-one with `input[]`, and the alignment is what
                // makes the latest-turn window agree with the mask
                // walkers in `crate::redact`, which compute the same
                // boundary off the raw wire and cannot tell that an item
                // held no text. Drop one here and the two halves disagree
                // on where the current turn starts — a replayed
                // `{"type": "reasoning", "encrypted_content": "…"}` (what
                // an agent client sends on every turn with reasoning
                // summaries off) or a `refusal`-only assistant message
                // would make the check pass see no model turn at all and
                // widen back to the whole conversation. An empty message
                // contributes nothing to any kind's scan, so keeping it
                // costs nothing.
                if let Some(text) = item.as_str() {
                    messages.push(ChatMessage::user(text.to_string()));
                    continue;
                }
                let text = responses_item_text(item);
                messages.push(match responses_item_role(item) {
                    Role::Assistant => ChatMessage::assistant(text),
                    Role::System | Role::Developer => ChatMessage::system(text),
                    Role::Tool | Role::Function => ChatMessage::tool(text),
                    Role::User => ChatMessage::user(text),
                });
            }
        }
        _ => {}
    }

    ChatFormat::new(model, messages)
}

/// The role a Responses-API `input[]` item replays.
///
/// This API does not spell every turn as a `role`-bearing message: a model
/// turn that called a tool is a bare `function_call` item, and the caller's
/// answer is a bare `function_call_output`. Reading only `role` therefore
/// used to report an agent's whole tool loop as user text, which both hid
/// the assistant turns from anything that reasons about conversation
/// structure and mislabelled tool results. The mapping below is the
/// Responses spelling of what `/v1/chat/completions` sends as an assistant
/// message with `tool_calls` followed by `role: "tool"` messages.
/// <https://platform.openai.com/docs/api-reference/responses/create>
pub(crate) fn responses_item_role(item: &Value) -> Role {
    match item.get("role").and_then(|v| v.as_str()) {
        Some("assistant") => return Role::Assistant,
        Some("system") | Some("developer") => return Role::System,
        Some(_) => return Role::User,
        None => {}
    }
    match item.get("type").and_then(|v| v.as_str()) {
        // The model asking for a tool, and its own reasoning.
        Some("function_call" | "custom_tool_call" | "reasoning") => Role::Assistant,
        // The caller answering that request.
        Some("function_call_output" | "custom_tool_call_output") => Role::Tool,
        _ => Role::User,
    }
}

/// Collect the plain, caller-supplied text of one Responses-API input
/// item, across every key on the `input`-item union that carries text the
/// model will see:
/// - `content` — message items;
/// - `output` — tool-result items (`function_call_output`,
///   `custom_tool_call_output`, `*_call_output`) the caller feeds back;
/// - `reason` — an `mcp_approval_response` justification;
/// - `summary` — a `reasoning` item's summary parts;
/// - `name` plus `arguments` / `input` — a replayed tool call. These carry
///   caller-controlled text straight to the model and a `function_call`
///   item has none of the other four keys, so without them the whole item
///   collapsed to empty text and was dropped from the scan: a block rule
///   that fires on `/v1/chat/completions` (where the same replayed call
///   rides `extra["tool_calls"]` and IS scanned) was bypassable by moving
///   the payload into a tool call on this surface. The same pair the
///   output scanner reads for a generated call.
///
/// A call's `call_id` is not scanned: tool-call ids are opaque handles,
/// left out of scan text on every surface
/// (`aibp_gateway::tool_calls::tool_calls_scan_text`).
///
/// `arguments` / `input` are rewritten by the mask walker
/// (`redact::redact_responses_item`); `name` is NOT, exactly as a
/// `tool_calls` function name is scanned but never rewritten on the chat
/// wire — a tool name is structural, and masking it would break the call
/// it identifies. So a Mask rule can report a hit on a tool NAME and
/// forward it; a Block rule still refuses. That asymmetry is deliberate
/// and shared with `/v1/chat/completions`.
///
/// A `reasoning` item's `content[]` parts are covered by the `content`
/// key above. Reasoning replayed on the REQUEST is caller-supplied text
/// entering the model like any other, so it is scanned — and masked, at
/// the same two slots (`redact::redact_responses_item`). Reasoning the
/// model GENERATES is a separate question and stays out of the
/// output-guardrail scope.
///
/// All are user-controlled content entering the model — the
/// `/v1/chat/completions` equivalent (a `role:"tool"` message) is
/// scanned, so leaving any of these unscanned would let the #719
/// surface-switch bypass survive on that channel. Each slot is a string
/// or an array of typed parts; we gather the `text` of each part and
/// ignore non-text parts (images, files). These items carry no `role`,
/// so the caller maps them to a user message (scanned by every guardrail
/// kind). Reading a key absent on other item types is a harmless no-op.
/// <https://platform.openai.com/docs/api-reference/responses/create>
pub(crate) fn responses_item_text(item: &Value) -> String {
    [
        item.get("content"),
        item.get("output"),
        item.get("reason"),
        item.get("summary"),
        item.get("name"),
        item.get("arguments"),
        item.get("input"),
    ]
    .into_iter()
    .flatten()
    .map(responses_value_text)
    .filter(|s| !s.is_empty())
    .collect::<Vec<_>>()
    .join("\n")
}

/// Plain text of one Responses-API content slot: a bare string, or the
/// concatenated `text` of an array of typed parts.
fn responses_value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Dispatch one concrete target's Responses-API passthrough. The caller
/// has already confirmed the target serves `/v1/responses` natively
/// ([`crate::dispatch::serves_natively`]) — which its vendor id implies
/// only for OpenAI itself, and which any vendor can declare — so the
/// URL is resolved per surface rather than from `api_base` alone.
#[allow(clippy::too_many_arguments)]
async fn responses_to_target(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    body: &Value,
    // The context tags this attempt's response carries back.
    mark: crate::responses_affinity::ResponseMark,
    model: &aibp_core::Model,
    model_id: &str,
    // Deadlines resolved by the caller across target → group → deployment
    // default (`routing::effective_timeouts`); this fn only applies them.
    timeouts: crate::routing::TimeoutBudget,
    request_id: &str,
    // Arc so the live-forward streaming path can carry the chain into its
    // end-of-stream observation (AIBP-Cloud#1010).
    chain: Arc<aibp_guardrails::GuardrailChain>,
    // #808: end-of-stream UsageEvent context for the verbatim streaming
    // path's Drop guard. Unused by the non-streaming / buffered paths,
    // which emit from the handler.
    started: Instant,
    // When THIS attempt began. The end-of-stream UsageEvent reports
    // `attempt_started.elapsed()` so `latency_ms` stays scoped to the
    // attempt (`started` spans the whole request — see `usage.rs`).
    attempt_started: Instant,
    requested_model: &str,
    api_key_id: &str,
    client_ctx: &ClientContext,
    attempt: AttemptInfo,
    reservation: &mut Option<aibp_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (routing dispatch only,
    // AIBP-Cloud#1087). The streaming path folds it into `reservation`
    // before the take below; the non-streaming path leaves it for the
    // handler to commit alongside `reservation`.
    member_reservation: &mut Option<aibp_ratelimit::MultiReservation>,
    // Input-side PII mask counts (#932) for the verbatim streaming path's
    // end-of-stream emit; the non-streaming/buffered emits happen in the
    // handler, which already holds them.
    input_redactions: crate::redact::RedactionCounts,
    // Input-side monitor hits (AIBP-Cloud#562), same lifecycle as
    // `input_redactions`.
    input_monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
) -> Result<ResponseDispatchSuccess, ProxyError> {
    let chain_arc = chain;
    let chain = chain_arc.as_ref();
    // Largest content cap any enabled content-capturing exporter wants, or
    // `None` when none do (AIBP-Cloud#947). The captured prompt is the
    // client-facing request body (post-#932-redaction), not the rewritten
    // outbound one, so the log shows what the caller sent.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );
    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    // Resolved PK id for per-PK telemetry attribution on the emitted
    // UsageEvent (AIBP-Cloud#867).
    let provider_key_id = pk_entry.id.clone();
    let api_key = crate::dispatch::require_api_key(&pk_entry.value, model)?.to_string();
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();

    // Only the outbound wire bytes outlive this block: the caller keeps its
    // body for fail-over, and reqwest holds these until the response head,
    // so a `Value` copy alive across the await would be a third copy of the
    // request (see `crate::util::outbound_json`).
    let (body_bytes, is_stream) = {
        let mut body = crate::effort_mapping::responses_request(body, model).into_owned();

        // Rewrite model field to upstream name.
        if let Some(m) = body.get_mut("model") {
            *m = Value::String(upstream_model.clone());
        }
        // A Gemini thought signature riding in a call id is for Gemini only.
        if let Some(input) = body.get_mut("input") {
            aibp_gateway::tool_calls::strip_thought_signatures_in_body(input);
        }

        // Apply the PK's `request.*` overrides to the outbound body, matching the
        // OpenAI bridge's chat() path and the /v1/messages passthrough. The
        // verbatim /v1/responses path builds the request directly (bypassing the
        // Hub), so without this the override pipeline silently no-ops for Codex
        // traffic (AIBP-Cloud#867 follow-up). Apply order: renames → constraints
        // → defaults; each is a no-op when its configured map is empty.
        if let Some(r) = pk_entry.value.request.as_ref() {
            aibp_provider_openai::overrides::apply_param_renames(&mut body, &r.param_renames);
            if let Some(constraints) = &r.param_constraints {
                aibp_provider_openai::overrides::apply_param_constraints(&mut body, constraints);
            }
            aibp_provider_openai::overrides::apply_default_body_fields(
                &mut body,
                &r.default_body_fields,
            );
        }
        let is_stream = body
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        (crate::util::outbound_json(&body)?, is_stream)
    };

    let url = aibp_gateway::url_cache::cached_endpoint_url(
        &pk_entry.id,
        "proxy/responses",
        // Every resolve_base_url_for input (#1017) via the shared constructor.
        &crate::dispatch::pk_surface_url_fingerprint(
            &pk_entry.value,
            aibp_core::ApiSurface::Responses,
        ),
        || {
            let base = crate::dispatch::resolve_base_url_for(
                &pk_entry.value,
                aibp_core::ApiSurface::Responses,
            )?;
            Ok::<_, crate::error::ProxyError>(crate::dispatch::build_openai_url(
                &base,
                "/responses",
            ))
        },
    )?;

    // Build headers explicitly so the PK's `request.default_headers` and
    // `request.forward_client_headers` can inject operator/client headers.
    // Bridge-owned headers go in FIRST; `apply_request_headers` skips
    // already-present keys + the reserved auth blacklist, so neither can
    // clobber auth.
    let mut headers = axum::http::HeaderMap::new();
    let auth_hv = HeaderValue::from_str(&format!("Bearer {api_key}")).map_err(|e| {
        ProxyError::Bridge(aibp_gateway::BridgeError::Config(format!(
            "api key contains invalid header chars: {e}"
        )))
    })?;
    headers.insert(axum::http::header::AUTHORIZATION, auth_hv);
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
        &crate::dispatch::upstream_header_ctx(
            &pk_entry.value,
            &pk_entry.id,
            model,
            model_id,
            client_ctx,
        ),
    );

    let client = crate::http_client::client_for(pk_entry.value.upstream_connection().as_ref());
    let mut req = url
        .post_on(&client)
        .headers(headers)
        .body(body_bytes.clone());
    // #554: non-streaming gets the E2E request timeout via reqwest's
    // request-level timeout. Streaming must NOT use it (it would cap the
    // whole stream); the streaming branch below enforces the per-chunk
    // read timeout instead.
    if !is_stream {
        if let Some(d) = timeouts.request {
            req = req.timeout(d);
        }
    }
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
    let upstream_resp =
        crate::stream_timeout::send_with_deadline(req, connect_deadline, send_started)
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
    // Serialized once the upstream has answered, not before: a copy made
    // up front would be alive for the whole upstream wait.
    let captured_prompt = content_cap.map(|_| serde_json::to_string(body).unwrap_or_default());

    let status = upstream_resp.status();

    if !status.is_success() {
        let status_u16 = status.as_u16();
        let retry_after = aibp_gateway::parse_retry_after(upstream_resp.headers());
        let message = upstream_resp.text().await.unwrap_or_default();
        let err = aibp_gateway::BridgeError::upstream_status_with_retry_after(
            status_u16,
            message.chars().take(1024).collect::<String>(),
            retry_after,
        );
        if let Some((ttl, reason)) = crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
        {
            state.runtime_status.mark_cooldown(model_id, ttl, reason);
        }
        return Err(ProxyError::Bridge(err));
    }

    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);

    // The target model's own vendor id, exactly as the bridged path and
    // every other endpoint label it. A literal was correct while this
    // path was reachable only from `provider == "openai"`; now that a key
    // declares which surfaces it serves, a `deepseek` (or `byo`) model
    // can take the verbatim passthrough too, and hard-coding "openai"
    // would split its metric series across two provider labels. The
    // billed amount is unaffected — that comes from the cost inlined on
    // the model document, not from this label.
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
    let is_stream = is_stream && crate::dispatch::upstream_body_is_sse(upstream_resp.headers());

    if is_stream {
        let headers = upstream_resp.headers().clone();

        // #719: when an output-hook guardrail with a hold-back streaming
        // policy (Window/BufferFull — any block-capable output chain) is
        // attached, the streaming response can't be forwarded token-by-token
        // — a blocked phrase would already be on the wire before it scans
        // clean, the same surface-switch bypass via `stream:true`. Mirror the
        // chat surface's secure default (BufferFull): hold the whole SSE
        // response, scan the assistant output text, then release the bytes
        // verbatim or block with 422. A monitor-only chain resolves to
        // EndOfStreamCheck — it can never block, so it must never hold the
        // stream back nor fail closed on the buffer cap (AIBP-Cloud#1010);
        // it takes the live-forward path below, which scans at end-of-stream
        // for observation. Requests with no output-hook guardrail keep the
        // zero-copy verbatim passthrough.
        let output_policy = aibp_guardrails::Guardrail::stream_output_policy(chain);
        let hold_back =
            aibp_guardrails::Guardrail::runs_on_output(chain) && output_policy.holds_back();
        let mut upstream_body: std::pin::Pin<
            Box<dyn futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>,
        > = Box::pin(upstream_resp.bytes_stream());
        let mut buf: Vec<u8> = Vec::new();
        // Held until this dispatch returns: the scan below still reads `buf`.
        let mut buf_held = crate::held_content::HeldBytes::default();
        let mut upstream_ttft_ms = 0;
        // Set when the hold-back cap is exceeded under `on_buffer_exceeded:
        // fail_open`: what was held goes out unscanned, ahead of the rest of
        // the response on the live-forward path below, with no output scan.
        let mut fail_open_prefix: Option<Vec<u8>> = None;
        if hold_back {
            // Hold the whole SSE response back to scan it, but cap what is
            // held so a huge (or malicious) upstream response can't OOM the
            // gateway. Mirror the chat surface's BufferFull policy (#466):
            // count the model-generated content as it arrives (#513) and,
            // past the cap, fail closed — or, under fail-open, release it
            // unscanned. The cap and the overflow policy are the chain's
            // folded `max_buffer_bytes` / `on_buffer_exceeded`, whether it
            // resolved to a window or a whole-response hold.
            let (max_buffer_bytes, on_exceeded_fail_open) = output_policy
                .hold_cap()
                .unwrap_or((aibp_guardrails::DEFAULT_STREAM_OUTPUT_BUFFER_BYTES, false));
            let stream = &mut upstream_body;
            // Effective streaming budget — applied to every buffered read,
            // consistent with the verbatim branch and the connect deadline.
            let read_to = timeouts.stream;
            let mut saw_chunk = false;
            // What `buf` holds (#513): content in `buf[..counted_upto]`,
            // which `max_buffer_bytes` caps (the SSE/JSON envelope is not
            // counted), and every raw byte, unterminated tail included.
            let mut held_content = crate::held_content::HeldBuffer::default();
            // A Responses stream repeats one logical output carrier in
            // delta, done, part, item, and terminal events. Keep that
            // bounded identity ledger across the entire held response.
            let mut responses_held_content = crate::held_content::ResponsesHeldContent::default();
            let mut counted_upto = 0usize;
            let mut exceeded = false;
            loop {
                // #554: bound each read so a stalled upstream fails over —
                // the buffer path hasn't sent anything to the client yet, so
                // a read timeout is a retryable failure, not a truncation.
                let next = match read_to {
                    Some(d) => tokio::time::timeout(d, stream.next())
                        .await
                        .map_err(|_| {
                            crate::cooldown::note_failure(
                                &state.runtime_status,
                                model_id,
                                model.cooldown.as_ref(),
                                aibp_gateway::BridgeError::Timeout {
                                    elapsed_ms: d.as_millis() as u64,
                                    cause: String::new(),
                                },
                            )
                        })
                        .map_err(ProxyError::Bridge)?,
                    None => stream.next().await,
                };
                let Some(chunk) = next else {
                    // #554: an upstream that returns 200 then closes with zero
                    // bytes is a first-chunk failure — fail over rather than
                    // serving an empty 200, matching the verbatim branch. Only
                    // when a stream timeout is configured, so a model without
                    // one keeps the pre-#554 behavior.
                    if !saw_chunk && read_to.is_some() {
                        let err = crate::cooldown::note_failure(
                            &state.runtime_status,
                            model_id,
                            model.cooldown.as_ref(),
                            aibp_gateway::BridgeError::StreamAborted,
                        );
                        return Err(ProxyError::Bridge(err));
                    }
                    break;
                };
                saw_chunk = true;
                let chunk = chunk
                    .map_err(|e| {
                        crate::cooldown::note_failure(
                            &state.runtime_status,
                            model_id,
                            model.cooldown.as_ref(),
                            aibp_gateway::BridgeError::UpstreamDecode(e.to_string()),
                        )
                    })
                    .map_err(ProxyError::Bridge)?;
                buf.extend_from_slice(&chunk);
                buf_held.set(buf.len());
                if upstream_ttft_ms == 0 && has_complete_responses_sse_event(&buf) {
                    upstream_ttft_ms = crate::attempt::measured_ms(attempt_started.elapsed());
                    crate::attribution::note_upstream_first_frame();
                }
                let end = counted_upto + crate::redact::last_frame_end(&buf[counted_upto..]);
                held_content.hold(
                    crate::held_content::responses_sse_held_frames(
