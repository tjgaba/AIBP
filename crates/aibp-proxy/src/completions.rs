//! `POST /v1/completions` — OpenAI-compatible legacy text completions.
//!
//! This endpoint is a thin passthrough to the provider's `/completions`
//! surface. The upstream `model` field is rewritten to the provider's own
//! model id, `stream: true` is refused, and everything else in the request
//! body is forwarded verbatim.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor — 401 if auth fails.
//! 2. Parse the body as a JSON object.
//! 3. Validate `model` is present.
//! 4. Resolve model name → `Model` in snapshot → 404 if absent.
//! 5. Check `allowed_models` → 403 if denied.
//! 6. Refuse `stream: true` → 400, before any upstream call (#1093).
//! 7. Look up Bridge on Hub → 503 if not registered.
//! 8. Call `bridge.complete(body, ctx)` → JSON response.
//! 9. Providers that don't support completions return 501.

use aibp_core::AppliedGuardrail;
use aibp_gateway::{
    BridgeCapability, BridgeError, ChatMessage, ChatResponse, FinishReason, UsageStats,
};
use aibp_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::{ErrorEnvelope, ProxyError};
use crate::state::ProxyState;

/// Per-request payload from a successful dispatch — carries the
/// response + provider + the bits the handler needs to emit a
/// UsageEvent on the success path (#403).
struct CompletionDispatchSuccess {
    response: Response,
    provider: String,
    /// UUID of the resolved Model row — required for UsageEvent
    /// `model_id`. Always populated on every success arm (including
    /// the 501 NotImplemented branch where no upstream call
    /// happened); every arm emits a usage event.
    model_id: String,
    /// Resolved ProviderKey UUID — feeds per-PK telemetry attribution
    /// (AIBP-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AIBP-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// The guardrails attached to this request, including a request that
    /// ends on the provider-unsupported branch after screening ran.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Legacy-completions response object `id` (`cmpl-…`). Empty on the 501
    /// NotImplemented path (no upstream call) and when the upstream omitted
    /// it (AIBP-Cloud#1289).
    provider_request_id: String,
    /// Upstream-reported token counts. `None` on the 501
    /// NotImplemented path (provider doesn't support completions)
    /// or on a 200 with no `usage` block (rare edge). Those paths emit a
    /// zero-token event.
    usage: Option<CompletionUsage>,
    /// Whether the request reached the provider. False only for the 501
    /// provider-unsupported branch.
    upstream_called: bool,
    /// Per-detector PII mask counts (#932), input + output merged.
    /// Attached to the emitted UsageEvent. Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AIBP-Cloud#562), input +
    /// output merged. Attached to the emitted UsageEvent.
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    /// True when the response leg was blocked by an OUTPUT guardrail
    /// AFTER the upstream billed for it (#911 [23]). The response body is
    /// the redacted 422, but `usage` still carries the billed counts so
    /// the UsageEvent (marked `guardrail_blocked`) keeps cp-api's budget
    /// ledger + /logs from under-reporting spend the provider charged for
    /// — the output analog of chat.rs's UpstreamCharge / responses.rs #543.
    guardrail_blocked: bool,
    /// The refusal's own text, from [`crate::attempt::gateway_error_message`],
    /// so the usage event names the block the way an input refusal does.
    /// Empty when nothing was blocked.
    guardrail_block_message: String,
    /// Captured request/response content for content-capturing exporters
    /// (AIBP-Cloud#947). `Some` only when an enabled exporter opted into
    /// `content_mode = full`; threaded to `fan_out` via the handler's emit,
    /// never to the CP sink.
    captured_content: Option<CapturedContent>,
}

/// Subset of the OpenAI legacy /v1/completions response `usage`
/// block surfaced for telemetry. Field naming mirrors the wire:
/// `prompt_tokens` + `completion_tokens` are both present (unlike
/// embeddings which has only prompt_tokens). Source:
/// <https://platform.openai.com/docs/api-reference/completions/object>
struct CompletionUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    /// `prompt_tokens_details.cached_tokens` — the upstream prompt-cache
    /// hits, already counted INSIDE `prompt_tokens` (AIBP-Cloud#1404).
    /// Reported by this endpoint for the same providers that report it
    /// on `/v1/chat/completions`; 0 when the upstream omits it, never
    /// inferred.
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aibp_gateway::ModalityTokens,
    /// `completion_tokens_details.reasoning_tokens` and `total_tokens`,
    /// recorded exactly as `/v1/chat/completions` records them; 0 when the
    /// upstream omits them.
    reasoning_tokens: u32,
    upstream_total_tokens: u32,
    /// True when any counter was filled by the local estimator because
    /// the upstream reported no usage (AIBP-Cloud#1074).
    usage_estimated: bool,
}

pub async fn completions(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Result-wrapped so an extractor-layer 413 (chunked body over the
    // cap) maps to the OpenAI envelope instead of axum's stock
    // text/plain rejection — same discriminate-then-map pattern as
    // chat.rs / messages.rs.
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = Instant::now();
    let Json(body) = match body {
        Ok(json) => json,
        // Answer through `reject` so the refusal still produces the access
        // log line + request metrics the handler tail emits for a served
        // request — the tail it never reaches.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/completions",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    crate::span_facts::note_request(
        &client,
        body.as_object()
            .map(aibp_obs::GenAiRequestParams::from_openai_completions),
    );
    let api_key_id = auth.entry.id.clone();
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.snapshot.load();

    // See `embeddings`: the handle is filled inside `dispatch` so the
    // failure branch — where a guardrail block lands — stamps the enforced
    // hits too (AIBP-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        &state,
        &snapshot,
        &auth,
        body,
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            // Audit MEDIUM-2 on PR #426: use the actual response
            // status, not a hardcoded 200. The 501 NotImplemented
            // branch returns `Ok(success)` with a 501 response —
            // logging status=200 there made it impossible for
            // operators to distinguish real successes from "provider
            // does not support completions". Matches the convention
            // PR #404 (responses) and PR #405 (rerank) adopted.
            let status = success.response.status().as_u16();
            emit_access_log(
                &model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                Some(success.provider_request_id.as_str()),
                &routing,
                None,
            );
            // One ProviderKey lookup for the metric emit + the usage event
            // below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                "/v1/completions",
                crate::request_metrics::Caller::new(&auth),
                crate::request_metrics::Upstream {
                    provider: &success.provider,
                    model: &model_name,
                    upstream_model: &success.upstream_model,
                    pk: pk.labels(),
                    is_fallback: routing.fallback_count() > 0,
                    ..Default::default()
                },
                status,
                elapsed,
            );
            // Issue #403: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs see /v1/completions traffic. The
            // route's own 501 records zero tokens.
            // One zero-token event per attempt that failed first (#655).
            // The route's own 501 is the terminal event below.
            let superseded = crate::usage_attr::split_route_refusal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::COMPLETIONS,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                superseded,
                false,
                success.guardrail_blocked,
                success.monitor_hits.clone(),
                success.redactions.clone(),
                &audit,
            );
            {
                let usage = success.usage.as_ref().unwrap_or(&CompletionUsage {
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    cached_prompt_tokens: 0,
                    cache_write_tokens: None,
                    modality: aibp_gateway::ModalityTokens::NONE,
                    reasoning_tokens: 0,
                    upstream_total_tokens: 0,
                    usage_estimated: false,
                });
                emit_usage_event(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    &success.model_id,
                    &model_name,
                    &api_key_id,
                    &success.provider,
                    &success.upstream_model,
                    &success.applied_guardrails,
                    status,
                    elapsed,
                    usage,
                    &success.provider_request_id,
                    &client,
                    success.guardrail_blocked,
                    &success.guardrail_block_message,
                    success.redactions.clone(),
                    success.monitor_hits.clone(),
                    success.captured_content.as_ref(),
                    &audit,
                    success.upstream_called,
                    routing.attempts.last(),
                );
            }
            success.response
        }
        Err(err) => {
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
            // AIBP-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/completions",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                elapsed,
            );
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::COMPLETIONS,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                Vec::new(),
                crate::redact::RedactionCounts::new(),
                &audit,
            );
            // A failure no attempt answers for — pre-dispatch, or after the
            // winner — is surfaced as one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::COMPLETIONS,
                    "openai",
                    &request_id,
                    &model_name,
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&audit),
                    crate::usage_attr::enforced_hits(&audit),
                    crate::usage_attr::guardrail_scores(&audit),
                    crate::usage_attr::bypass_reason(&audit),
                );
            }
            err.into_response()
        }
    }
}

/// Build a [`ChatFormat`](aibp_gateway::ChatFormat) of user messages from
/// the legacy completions `prompt` so the input guardrail chain can scan it
/// (#545). `prompt` is a string, an array of strings, or an array of token
/// ids / token-id arrays; only the string forms carry scannable text (token
/// ids are integers — skipped). Never sent upstream.
fn completions_input_to_chat(model: &str, body: &Value) -> aibp_gateway::ChatFormat {
    let messages = match body.get("prompt") {
        Some(Value::String(s)) if !s.is_empty() => {
            vec![aibp_gateway::ChatMessage::user(s.clone())]
        }
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|it| it.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| aibp_gateway::ChatMessage::user(s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    aibp_gateway::ChatFormat::new(model, messages)
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    auth: &AuthenticatedKey,
    mut body: Value,
    request_id: &str,
    client_ctx: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<CompletionDispatchSuccess, ProxyError> {
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ProxyError::InvalidRequest("missing `model` field".into()))?
        .to_string();
    let model_name = model_name.as_str();

    let model_entry = crate::model_resolve::resolve_model(snapshot, model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.to_string()))?;

    if !auth.key().can_access(snapshot, model_name) {
        return Err(ProxyError::ModelForbidden(model_name.to_string()));
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    // #1093: this route has no streaming relay, and the dispatch below reads
    // the upstream answer as a single JSON document. Forwarding `stream` had
    // the provider generate — and charge for — a response the gateway then
    // failed to decode, so the caller got a 502 and no usage was recorded.
    // Refuse it here, before the provider is contacted.
    //
    // Rejected AFTER model resolution so an unknown model still answers 404
    // (matching the other JSON endpoints' precedence), and BEFORE the
    // guardrail chain and the rate-limit reservation so a request that
    // cannot be served burns neither — the same placement /v1/images/edits
    // uses for its own `stream` refusal.
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return Err(ProxyError::InvalidRequest(
            "`stream` is not supported on /v1/completions; \
             use /v1/chat/completions for streaming"
                .into(),
        ));
    }

    // #545: /v1/completions must run input guardrails. Before this it
    // forwarded the user `prompt` to the upstream with no configured
    // content/DLP check, so a block enforced on /v1/chat/completions was
    // bypassable by switching surface. Run the check BEFORE the rate-limit
    // reservation so a content-policy refusal doesn't burn an RPM slot
    // (matching /v1/chat/completions).
    let guardrail_ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.guardrail_index.resolve(&guardrail_ctx);
    let applied_guardrails = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();
    let mut input_seg_counts = crate::redact::RedactionCounts::new();
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    if !resolved_chain.is_empty() {
        let chat = completions_input_to_chat(model_name, &body);
        let (verdict, hits) =
            aibp_guardrails::Guardrail::check_input_non_segment_observed(&resolved_chain, &chat)
                .await;
        monitor_hits.extend(hits);
        // Segment pass: one Bedrock call over the prompt slots; an
        // ANONYMIZE disposition writes the masked text back into the body
        // (#932 bedrock follow-up).
        let verdict = crate::redact::moderate_body(
            &resolved_chain,
            crate::redact::Direction::Input,
            Some(model_name),
            verdict,
            &mut input_seg_counts,
            &mut monitor_hits,
            |g| crate::redact::redact_completions_request(g, &mut body),
        )
        .await;
        if let aibp_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // Per #153 the matched-pattern detail stays in ops logs only.
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %model_name,
                reason = %reason,
                "guardrail blocked /v1/completions request",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
        }
    }

    // #932: mask-action PII rules rewrite the prompt in place AFTER the
    // block check passes, BEFORE the body is forwarded upstream.
    let mut redactions = crate::redact::redact_completions_request(&resolved_chain, &mut body);
    crate::redact::merge_counts(&mut redactions, input_seg_counts);

    // Content capture (AIBP-Cloud#947): the client-facing request body
    // (post-redaction, so masked PII stays masked in the exported content),
    // gated on an exporter actually wanting content.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );

    let model_rl =
        crate::quota::ModelRateLimit::from_model(model_name, &model_entry.id, &model_entry.value);
    let reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // A Model Group walks its targets (AIBP-Cloud#1111); every per-target
    // input — provider, key, bridge, deadline — comes from the target.
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        client_ctx,
        model_name,
        &model_entry,
        routing_out,
        |_| true,
        |(answered, ..): &(Result<Value, BridgeError>, String, String)| {
            answered.as_ref().err().map(ToString::to_string)
        },
        |target, timeouts| {
            let body = &body;
            async move {
                let provider =
                    crate::dispatch::require_provider(&target.model)?.to_ascii_lowercase();
                let pk_entry = crate::dispatch::resolve_provider_key(snapshot, &target.model)?;
                let bridge = crate::dispatch::resolve_bridge(&state.hub, &pk_entry.value)
                    .ok_or(ProxyError::ProviderUnavailable)?;
                // #554: apply the configured request `timeout` as the upstream deadline.
                let mut ctx = crate::dispatch::bridge_ctx(
                    request_id,
                    &target.id,
                    Arc::new(target.model.clone()),
                    &pk_entry.id,
                    Arc::new(pk_entry.value.clone()),
                    Some(client_ctx),
                );
                if let Some(d) = timeouts.request {
                    ctx = ctx.with_deadline(d);
                }
                // #701: mark each failed attempt on the runtime status, so the
                // cooldown / circuit-breaker sees flapping upstreams even when
                // a later retry recovers the request. `note_failure` is a
                // no-op for non-triggering categories.
                let answered = match bridge.complete(body, &ctx).await {
                    Ok(v) => Ok(v),
                    Err(
                        e @ BridgeError::UnsupportedCapability(BridgeCapability::TextCompletions),
