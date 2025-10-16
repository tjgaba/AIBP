//! `POST /v1/rerank` — Cohere-style rerank pass-through.
//!
//! This endpoint proxies rerank requests to the upstream provider.
//! The `model` field is resolved and authorised via the same path as
//! chat completions. The body is forwarded verbatim after rewriting the
//! `model` field to the upstream model name, and the response is relayed
//! verbatim except for that same field, restamped back to the name the
//! caller addressed (`model_echo`).
//!
//! Providers that support rerank natively (Cohere, Voyage, etc.) should
//! be configured with a `base_url` pointing to their rerank endpoint root.
//! The gateway appends `/v1/rerank`.

use aibp_core::AppliedGuardrail;
use aibp_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Per-request payload from a successful dispatch — carries the
/// response + provider + the bits the handler needs to emit a
/// UsageEvent on the success path (#405).
struct RerankDispatchSuccess {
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
    /// Rerank response object `id` (Cohere sends one; Jina-style upstreams
    /// do not). Empty when the upstream omitted it (AIBP-Cloud#1289).
    provider_request_id: String,
    /// The `{kind, hook}` set of guardrails that governed this request (#379
    /// parity) — surfaced on the emitted UsageEvent.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Upstream-reported token count. `None` on a 200 with no
    /// recognisable usage field (provider returned malformed body,
    /// or a wire shape this gateway doesn't yet support). Handler
    /// gates UsageEvent emission on this being `Some`.
    usage: Option<RerankUsage>,
    /// Per-detector PII mask counts (#932/#696) applied to the request.
    /// Attached to the emitted UsageEvent. Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AIBP-Cloud#562).
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    /// Captured request/response content for content-capturing exporters
    /// (#700, LiteLLM parity: the full rerank response JSON). `Some` only
    /// when an exporter opted into `content_mode = full`.
    captured_content: Option<CapturedContent>,
}

/// Rerank has no completion side — only the input (query + docs)
/// gets tokenised. Wire shapes by provider:
/// - Cohere: `meta.billed_units.input_tokens`
/// - Jina: `usage.total_tokens`
/// - OpenAI-compat: `usage.prompt_tokens` / `usage.input_tokens`
///
/// All three end up here as a single `prompt_tokens` counter
/// because cp-api's `dpmgr_usage_events` table has no rerank-
/// specific columns; the value is what gets multiplied by the
/// model's per-token price for billing.
pub(crate) struct RerankUsage {
    pub(crate) prompt_tokens: u32,
    /// `usage.total_tokens` as reported.
    pub(crate) upstream_total_tokens: Option<u32>,
}

pub async fn rerank(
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
                "/v1/rerank",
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
        .unwrap_or("")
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
        &mut body,
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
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
                "/v1/rerank",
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
            // One zero-token event per attempt that failed before the
            // winner (#655).
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::RERANK,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                &routing.attempts,
                /* terminal_last */ false,
                false,
                Vec::new(),
                crate::redact::RedactionCounts::new(),
                &audit,
            );
            // Issue #405: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs see /v1/rerank traffic. An upstream
            // that reports no token count (Cohere bills search units) still
            // gets its event, at zero tokens.
            {
                let usage = success.usage.as_ref().unwrap_or(&RerankUsage {
                    prompt_tokens: 0,
                    upstream_total_tokens: None,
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
                    success.redactions.clone(),
                    success.monitor_hits.clone(),
                    success.captured_content.as_ref(),
                    &audit,
                    routing.winner(),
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
                "/v1/rerank",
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
                crate::operation::RERANK,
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
                    crate::operation::RERANK,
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
/// the rerank `query` + `documents` so the input guardrail chain can scan
/// them (#545). Documents may be plain strings or `{ "text": ... }`
/// objects; both are collected. Never sent upstream.
fn rerank_input_to_chat(model: &str, body: &Value) -> aibp_gateway::ChatFormat {
    let mut messages = Vec::new();
    if let Some(q) = body.get("query").and_then(|v| v.as_str()) {
        if !q.is_empty() {
            messages.push(aibp_gateway::ChatMessage::user(q.to_string()));
        }
    }
    if let Some(docs) = body.get("documents").and_then(|v| v.as_array()) {
        for d in docs {
            let text = d
                .as_str()
                .or_else(|| d.get("text").and_then(|t| t.as_str()))
                .unwrap_or("");
            if !text.is_empty() {
                messages.push(aibp_gateway::ChatMessage::user(text.to_string()));
            }
        }
    }
    aibp_gateway::ChatFormat::new(model, messages)
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    auth: &AuthenticatedKey,
    body: &mut Value,
    request_id: &str,
    client_ctx: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<RerankDispatchSuccess, ProxyError> {
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ProxyError::InvalidRequest("`model` field missing".into()))?
        .to_string();

    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;

    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()));
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    // #545: /v1/rerank must run input guardrails. Before this it forwarded
    // the user `query` + `documents` with no configured content/DLP check,
    // so a block enforced on /v1/chat/completions was bypassable by
    // switching surface. Run before the rate-limit reservation so a
    // content-policy refusal doesn't burn an RPM slot. (Output is reranked
    // indices/scores, not generated text, so there is no output hook.)
    let guardrail_ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.guardrail_index.resolve(&guardrail_ctx);
    // Record which guardrails govern this request (#379 parity) so the emitted
    // UsageEvent surfaces them in Logs, like chat / messages. Empty when no
    // guardrail is attached.
    let applied_guardrails = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    if !resolved_chain.is_empty() {
        let chat = rerank_input_to_chat(&model_name, &*body);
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
                "guardrail blocked /v1/rerank request",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
        }
    }

    // #932/#696: mask-action PII rules rewrite `query` + `documents[]` in
    // place AFTER the block check passes, BEFORE the body is forwarded
    // upstream. Pre-#696 a mask-action detector was a silent no-op here.
    let redactions = crate::redact::redact_rerank_request(&resolved_chain, body);

    // Content capture (#700): the client-facing request body
    // (post-#932-redaction) is the prompt; the response is the upstream's
    // rerank JSON verbatim (LiteLLM parity), both truncated at the cap.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    let reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // A Model Group walks its targets (AIBP-Cloud#1111). Each attempt
    // rewrites its own copy of the body — the `model` field and the PK's
    // `request.*` overrides belong to the target it is sent to.
    let base_body: &Value = body;
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        client_ctx,
        &model_name,
        &model_entry,
        routing_out,
        |_| true,
        |_| None,
        |target, timeouts| {
            let model_name = &model_name;
            async move {
                let model = &target.model;

                // Provider routing key, derived from `Model.provider` as a
                // lowercase string. Per #302 Phase A this dispatch path
                // identifies Cohere/Jina by their models.dev catalog id rather
                // than by a closed enum variant — the `Provider` enum was
                // collapsed into the open `ProviderKey.provider` string + the
                // closed 5-value `Adapter` set used by `Hub::dispatch_two_tier`,
                // but rerank's vendor-specific wire shape (Cohere/Jina each
                // have a native rerank surface that bypasses the Bridge trait)
                // doesn't fit either of those, so this path stays keyed on
                // `Model.provider`. The string values ("openai", "cohere",
                // "jina") are the same labels emitted in metrics/access logs
                // today, so dashboards keep working unchanged.
                let provider_label = model
                    .provider
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string());

                // Per #168 + #213 Phases 1–2: `/v1/rerank` accepts OpenAI-,
                // Cohere-, and Jina-shape upstreams. All three speak the same
                // body shape (`{model, query, documents, top_n, ...}`) at
                // `…/v1/rerank` with `Authorization: Bearer …` auth, so the
                // gateway forwards verbatim with only the `model` field
                // rewritten. Anthropic, Gemini, and DeepSeek do not expose
                // this surface — routing a Model with one of those providers
                // here would silently 404 upstream, so reject explicitly at
                // the gateway boundary (parallel to `/v1/responses` §4.6).
                //
                // Voyage AI is intentionally NOT in this set despite also
                // having `/v1/rerank` — Voyage uses `top_k` (not `top_n`) on
                // request and `data` (not `results`) on response, so it
