//! `POST /v1/images/generations` — image generation pass-through.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor — 401 if auth fails.
//! 2. Parse the body as a JSON object.
//! 3. Validate `model` field is present.
//! 4. Resolve model name → `Model` in snapshot → 404 if absent.
//! 5. Check `allowed_models` → 403 if denied.
//! 6. Look up Bridge on Hub → 503 if not registered.
//! 7. Call `bridge.generate_image(body, ctx)` → JSON response.
//! 8. Providers that don't support image generation return 501.

use aibp_core::AppliedGuardrail;
use aibp_gateway::{BridgeCapability, BridgeError};
use aibp_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::{ErrorEnvelope, ProxyError};
use crate::state::ProxyState;

/// Per-request payload from a successful dispatch — carries the
/// response + the bits the handler needs to emit a UsageEvent (#407).
struct ImageDispatchSuccess {
    response: Response,
    provider: String,
    /// UUID of the resolved Model row — required for UsageEvent
    /// `model_id`. Always present on success.
    model_id: String,
    /// Resolved ProviderKey UUID — feeds per-PK telemetry attribution
    /// (AIBP-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AIBP-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// The `{kind, hook}` set of guardrails that governed this request (#379
    /// parity) — surfaced on the emitted UsageEvent.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// The upstream `usage` block when the model returns one
    /// (gpt-image-1). `None` for models that don't (dall-e-3) — those
    /// still emit a zero-token event so the request is visible +
    /// attributed.
    usage: Option<aibp_gateway::UsageStats>,
    /// `false` on the 501 NotImplemented branch (provider lacks image
    /// generation → no upstream call). That path still emits a zero-token
    /// event.
    upstream_called: bool,
    /// Per-detector PII mask counts (#932/#696) applied to the prompt.
    /// Attached to the emitted UsageEvent. Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AIBP-Cloud#562).
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    /// Captured request/response content for content-capturing exporters
    /// (#700, LiteLLM parity: the full image response JSON — url or
    /// b64_json — truncated at the capture cap). `Some` only when an
    /// exporter opted into `content_mode = full`.
    captured_content: Option<CapturedContent>,
}

pub async fn image_generations(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Result-wrapped so an extractor-layer 413 maps to the OpenAI
    // envelope — see completions.rs.
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = Instant::now();
    let Json(body) = match body {
        Ok(json) => json,
        // Answer through `reject` — see completions.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/images/generations",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.snapshot.load();

    // See `embeddings`: filled inside `dispatch` so the failure branch —
    // where a guardrail block lands — stamps the enforced hits too
    // (AIBP-Cloud#1330 / #1024).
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
            // The actual response status, not a hardcoded 200: the 501
            // NotImplemented branch also returns `Ok(success)`, and calling
            // it a 200 both mislabels the access log and books it as
            // `outcome="success"` on the request metrics. Same fix #426 made
            // for completions / responses / rerank.
            let status = success.response.status().as_u16();
            emit_access_log(
                "/v1/images/generations",
                &model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                None,
            );
            // One ProviderKey lookup for the metric emit + the usage event
            // below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                "/v1/images/generations",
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
            // One zero-token event per attempt that failed first (#655).
            // The route's own 501 is the terminal event below.
            let superseded = crate::usage_attr::split_route_refusal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::IMAGE_GENERATION,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                superseded,
                false,
                false,
                success.monitor_hits.clone(),
                success.redactions.clone(),
                &audit,
            );
            // Issue #407: emit UsageEvent so cp-api's budget ledger +
            // /logs see image-generation traffic. Pre-#407 the handler
            // dropped the event entirely. Every request emits, the route's
            // own 501 included, at zero tokens when there are none to
            // report. Tokens come from the upstream
            // `usage` block when present (gpt-image-1); dall-e-3 has no
            // usage block → zero tokens (precise per-image cost is a
            // documented cross-repo follow-up — needs image-count /
            // size / quality on the wire + cp-api pricing).
            {
                emit_usage_event(
                    &state,
                    &snapshot,
                    &pk,
                    "/v1/images/generations",
                    crate::operation::IMAGE_GENERATION,
                    &request_id,
                    &success.model_id,
                    &model_name,
                    &api_key_id,
                    &success.provider,
                    &success.upstream_model,
                    &success.applied_guardrails,
                    status,
                    elapsed,
                    success.usage.as_ref().unwrap_or(&Default::default()),
                    &client,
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
                "/v1/images/generations",
                &model_name,
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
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
                "/v1/images/generations",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs with a
            // zero-token event (status + error class), instead of dropping it.
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::IMAGE_GENERATION,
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
            // winner — is one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::IMAGE_GENERATION,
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

/// Build a [`ChatFormat`](aibp_gateway::ChatFormat) from the image
/// generation `prompt` so the input guardrail chain can scan it (#545).
/// Never sent upstream.
fn images_input_to_chat(model: &str, body: &Value) -> aibp_gateway::ChatFormat {
    let messages = match body.get("prompt").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => vec![aibp_gateway::ChatMessage::user(s.to_string())],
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
) -> Result<ImageDispatchSuccess, ProxyError> {
    // Owned so the #696 in-place prompt masking below can borrow `body`
    // mutably.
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

    // #1101: partial-image SSE (`stream: true`) is not relayed on this
    // route, and the dispatch below reads the upstream answer as a single
    // JSON document. Forwarding `stream` had the provider generate — and
    // charge for — a stream the gateway then failed to decode; that decode
    // failure is retryable, and this route retries it, so ONE caller
    // request re-ran the generation for
    // the whole retry budget and still answered 502.
    //
    // Refuse it here, before the provider is contacted, and in the same
    // words `/v1/images/edits` already uses — the two are one family and a
    // caller should not have to learn two refusals. Unlike /v1/completions
    // there is no streaming route to point at, so the message names none.
    //
    // Rejected AFTER model resolution so an unknown model still answers 404
    // (matching the other JSON endpoints' precedence), and BEFORE the
    // guardrail chain and the rate-limit reservation so a request that
    // cannot be served burns neither.
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return Err(ProxyError::InvalidRequest(
            "`stream` is not supported on /v1/images/generations".into(),
        ));
    }

    // #545: /v1/images/generations must run input guardrails. Before this it
    // forwarded the user `prompt` with no configured content/DLP check, so a
    // block enforced on /v1/chat/completions was bypassable by switching
    // surface. Run before the rate-limit reservation so a content-policy
    // refusal doesn't burn an RPM slot. (Output is an image, not scannable
    // text, so there is no output hook.)
    let guardrail_ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.guardrail_index.resolve(&guardrail_ctx);
    *audit_out = resolved_chain.audit_log();
    // Record which guardrails govern this request (#379 parity) so the emitted
    // UsageEvent surfaces them in Logs, like chat / messages. Empty when no
    // guardrail is attached.
    let applied_guardrails = resolved_chain.applied().to_vec();
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    if !resolved_chain.is_empty() {
        let chat = images_input_to_chat(model_name, &body);
        let (verdict, hits) =
            aibp_guardrails::Guardrail::check_input_observed(&resolved_chain, &chat).await;
        monitor_hits.extend(hits);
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
                "guardrail blocked /v1/images/generations request",
            );
            return Err(crate::error::guardrail_block_error(
