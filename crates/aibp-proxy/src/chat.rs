//! `POST /v1/chat/completions` handler.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor runs first — rejects unauthenticated
//!    requests with a 401 envelope.
//! 2. Parse [`ChatFormat`] from the JSON body.
//! 3. Resolve `req.model` against the snapshot's Model table → 404 if
//!    absent.
//! 4. Check the ApiKey's `allowed_models` whitelist → 403 if disallowed.
//! 5. Look up the matching `Bridge` on the Hub by `Model::provider()` →
//!    503 if no bridge registered.
//! 6. Rate-limit pre-commit; build [`BridgeContext`] and dispatch:
//!    - `stream == true`  → `chat_stream` + Sse response
//!    - otherwise          → `chat` + JSON response rendered as OpenAI
//! 7. On completion: record metrics + emit one structured access log
//!    line. Errors surface via [`ProxyError`] which carries the right
//!    status, error type, and (for rate-limits) Retry-After.

use aibp_cache::{semantic_prompt_text, Cache, CacheKey, SemanticCacheStore};
use aibp_core::models::CacheBackend;
use aibp_core::models::{CacheScope, SemanticCacheConfig};
use aibp_core::{AibpSnapshot, AppliedGuardrail};
use aibp_gateway::{BridgeError, ChatFormat, ChatResponse};
use aibp_guardrails::GuardrailVerdict;
use aibp_obs::{
    content_capture_cap, AccessLog, CapturedContent, LatencyLabels, UsageEvent, UsageLabels,
};
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::{Stream, StreamExt};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::attempt::RecordsStreamRefusal;
use crate::attempt::{attempt_error_message, routing_error_class, AttemptRecord, RoutingTelemetry};
use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::render::{render_chunk, render_response};
use crate::routing::{is_retryable, resolve_attempt_models, AttemptModel, RoutingRequest};
use crate::state::ProxyState;

/// Header set on every non-streaming response indicating whether the
/// response came from the cache (`hit`), the upstream (`miss`), or the
/// upstream because the caller sent `Cache-Control: no-cache` (`bypass`).
pub const CACHE_HEADER: &str = "x-aibp-cache";

/// On a cache hit, which matching layer served it: `exact` or
/// `semantic`. Absent on miss/bypass.
pub const CACHE_LAYER_HEADER: &str = "x-aibp-cache-layer";

/// On a semantic cache hit, the cosine similarity between the request
/// and the stored entry (4 decimal places). Absent otherwise.
pub const CACHE_SIMILARITY_HEADER: &str = "x-aibp-cache-similarity";

struct DispatchFailure {
    model_id: Option<String>,
    charge: Option<UpstreamCharge>,
    err: ProxyError,
    routing: RoutingTelemetry,
}

impl DispatchFailure {
    fn new(model_id: Option<String>, charge: Option<UpstreamCharge>, err: ProxyError) -> Self {
        Self {
            model_id,
            charge,
            err,
            routing: RoutingTelemetry::default(),
        }
    }

    fn with_routing(mut self, routing: RoutingTelemetry) -> Self {
        self.routing = routing;
        self
    }
}

// Per-attempt cooldown decision lives in `crate::cooldown` so every
// dispatch path (chat, messages, responses, audio, rerank) shares the
// same logic. See cooldown.rs for the audit context (#264 H-1).
use crate::cooldown::decide_cooldown;

pub async fn chat_completions(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Issue #324: catch the JSON-extractor rejection here so we can
    // map it to OpenAI's documented 400 invalid_request_error wire
    // shape. Axum's `Json<T>` extractor returns 422 on JsonDataError
    // (valid-JSON-but-missing-required-field, e.g. no `model`),
    // which diverges from OpenAI — every SDK that branches on 400
    // vs 422 sees different semantics here than it does talking to
    // api.openai.com. Same discriminate-then-map pattern as
    // messages.rs (#336) which already handles this for /v1/messages.
    body: Result<Json<ChatFormat>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = Instant::now();
    let method = "POST";
    let path = "/v1/chat/completions";
    let mut req = match body {
        Ok(Json(r)) => r,
        // Classify the body-extractor failure (malformed JSON vs 413 cap
        // vs transport read error) via the shared helper, then answer
        // through `reject` so the rejection lands in the access log and
        // the request metrics like every other terminal path here.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                method,
                path,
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
    let model_name = req.model.clone();
    crate::span_facts::note_request(&client, Some(crate::span_facts::chat_params(&req)));

    // Filled by `dispatch` once the per-request guardrail chain resolves;
    // read below to attach `applied_guardrails` to the telemetry event on
    // both the success and failure (guardrail-block) paths (#379).
    let mut applied_guardrails: Vec<AppliedGuardrail> = Vec::new();
    // Filled by `dispatch` with per-detector PII mask counts (#932), same
    // dual-path lifecycle as `applied_guardrails`.
    let mut redaction_counts = crate::redact::RedactionCounts::new();
    // Filled by `dispatch` with monitor-mode guardrail observations
    // (AIBP-Cloud#562), same dual-path lifecycle as `applied_guardrails`.
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    // Filled by `dispatch` with the request's ENFORCE-mode audit handle
    // (AIBP-Cloud#1330 / #1024), same dual-path lifecycle again — the
    // guardrail-block path is exactly where a `blocked` hit is recorded.
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // One snapshot for the whole request (#941). Dispatch, the quota gate,
    // the terminal metric emits and the usage events all read this handle
    // instead of loading their own, so a request sees ONE config generation
    // rather than one per emit.
    let snapshot = state.snapshot.load();
    let outcome = dispatch(
        &state,
        &snapshot,
        &auth,
        &mut req,
        &request_id,
        started,
        &client,
        &mut applied_guardrails,
        &mut redaction_counts,
        &mut monitor_hits,
        &mut audit,
    )
    .await;

    match outcome {
        Ok(mut success) => {
            let status = 200;
            let elapsed = started.elapsed();
            // #890 req-4: normalise the inbound client type once.
            let client_type = state.client_classifier.classify(&client.user_agent);
            // One ProviderKey lookup for both terminal metric emits and the
            // winner's usage event below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            // `telemetry_handled_by_stream` alone is NOT "the response is a
            // stream": the BUFFERED ensemble path sets it too, to mean "the
            // sub-call emits already covered this request". That one has no
            // later emitter to write a parked line, so the conjunction is
            // what keeps its line from disappearing.
            let streamed = req.is_streaming() && success.telemetry_handled_by_stream;
            let deferred_metrics = record_success(
                &state,
                &pk,
                &auth,
                &success.provider,
                &model_name,
                client_type,
                req.is_streaming(),
                success.routing.fallback_count() > 0,
                status,
                &success,
                elapsed,
                streamed.then_some(started),
            );
            if let Some(deferred_metrics) = deferred_metrics {
                // A streamed response has no outcome yet: the head exists, nothing
                // has been delivered, and whether the caller reads it to the end
                // or walks away is minutes from being known. Park the line and
                // let whichever terminal emitter ends the request write it, with
                // that emitter's status, tokens and message (AIBP-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        method,
                        path,
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &model_name)
                    .with_routing(&success.routing),
                    deferred_metrics,
                );
            } else {
                emit_access_log(
                    method,
                    path,
                    status,
                    elapsed,
                    Some(success.provider.as_str()),
                    Some(&model_name),
                    Some(&api_key_id),
                    success.prompt_tokens,
                    success.completion_tokens,
                    success.total_tokens,
                    &request_id,
                    Some(success.provider_request_id.as_str()),
                    &success.routing,
                    None,
                    Some(aibp_obs::CacheAccessLog {
                        status: success.cache_status.as_str(),
                        hit_layer: success.cache_hit_layer.map(|l| l.as_str()),
                    }),
                );
            }
            // Per #655: emit a zero-token event for each failed attempt
            // that preceded the winner (non-streaming fallover). No-op for
            // direct-model success, cache hits, and the single-attempt
            // streaming path.
            emit_failed_attempts(
                &state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &applied_guardrails,
                &success.routing.attempts,
                // The winner's success event carries the content.
                /* content_for_last */
                None,
                // ...and the terminal trace spans.
                /* terminal_last */
                false,
                &audit,
            );
            // The streaming path wires the WINNER's telemetry into the SSE
            // stream's on_complete callback (it has to wait for the
            // terminal chunk to read the upstream's `usage` block). Calling
            // `emit_usage_event` here for streaming would double-emit — once
            // with all-zero tokens at handler return, then again with the
            // real values at stream end.
            if !success.telemetry_handled_by_stream {
                // Winning-attempt metadata (#655). Direct models / cache
                // hits have no recorded attempt → defaults (index 0,
                // "initial", empty target). `latency_ms` is scoped to the
                // winning attempt itself; the access log above carries the
                // user-perceived total.
                let winner = success.routing.winner();
                let winner_latency = winner
                    .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                    .unwrap_or(elapsed);
                // AIBP-Cloud#790: the event's model_id is the winning
                // TARGET's id so pricing resolves against it. With no
                // winner it is `Success::model_id`: a cache hit's
                // dispatchable id (empty for a group), an ensemble's own.
                let event_model_id = winner
                    .map(|w| w.target_model_id.as_str())
                    .unwrap_or(&success.model_id);
                emit_usage_event(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    event_model_id,
                    &model_name,
                    &api_key_id,
                    status,
                    winner_latency,
                    success.prompt_tokens.unwrap_or(0) as u32,
                    success.completion_tokens.unwrap_or(0) as u32,
                    UsageExtras {
                        cached_prompt_tokens: success.cached_prompt_tokens,
                        cache_write_tokens: success.cache_write_tokens,
                        modality: success.modality,
                        cache_creation_ttl: success.cache_creation_ttl,
                        reasoning_tokens: success.reasoning_tokens,
                        upstream_total_tokens: success.upstream_total_tokens,
                        reasoning_folded_into_completion: success.reasoning_folded_into_completion,
                        cache_creation_tokens: success.cache_creation_tokens,
                        cache_read_tokens: success.cache_read_tokens,
                        usage_estimated: success.usage_estimated,
                        provider_request_id: success.provider_request_id.clone(),
                        provider_model_version: success.provider_model_version.clone(),
                        service_tier: success.service_tier.clone(),
                        finish_reason: success.finish_reason.clone(),
                        bypass_reason: success.bypass_reason.clone().unwrap_or_default(),
                        cache_status: success.cache_status.as_str().to_string(),
                        cache_hit_layer: success
                            .cache_hit_layer
                            .map(|l| l.as_str().to_string())
                            .unwrap_or_default(),
                        cache_similarity: success.cache_similarity,
                        cache_hit_saved_input_tokens: success.cache_hit_saved_input_tokens,
                        cache_hit_saved_output_tokens: success.cache_hit_saved_output_tokens,
                        // Non-streaming: nothing was streamed, so there is no
                        // upstream TTFT; the caller waited for the whole
                        // response, which is the request clock.
                        upstream_ttft_ms: 0,
                        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
                        attempt_index: winner.map(|w| w.index).unwrap_or(0),
                        attempt_kind: winner.map(|w| w.kind).unwrap_or("initial").to_string(),
                        attempt_model: winner.map(|w| w.target_model.clone()).unwrap_or_default(),
                        error_class: String::new(),
                        error_message: String::new(),
                        applied_guardrails: applied_guardrails.clone(),
                        redacted_entity_counts: redaction_counts.clone(),
                        guardrail_monitor_hits: monitor_hits.clone(),
                    },
                    success.cost_usd,
                    /* guardrail_blocked */ false,
                    &client,
                    success.captured_content.take(),
                    /* terminal */ true,
                    // A cache hit records no attempt AND contacted no
                    // upstream; any other no-attempt success did.
                    /* dispatched */
                    winner.is_some() || success.cache_hit_layer.is_none(),
                    &audit,
                );
            }
            // Inject x-ratelimit-* headers so OpenAI SDK clients see the
            // current window state. We peek *after* the commit so
            // remaining-requests reflects the post-dispatch tally.
            let rl_limits = auth.key().rate_limit.clone().unwrap_or_default();
            if let Some(rl_status) = state.limiter.peek(&api_key_id, &rl_limits).await {
                crate::render::inject_ratelimit_headers(&mut success.response, &rl_status);
                // `model_name` is the caller's raw string; it must be
                // collapsed to the configured set before it becomes a
                // Prometheus label, exactly as the failure path below
                // does (#451, and the `Upstream::model` contract in
                // `request_metrics`). This family was the one that got
                // it wrong: a wildcard alias serves unboundedly many
                // concrete names off one row, so the raw value let a
                // caller mint a series per request.
                state.metrics.set_rate_limit_remaining(
                    &api_key_id,
                    auth.api_key_name()
                        .unwrap_or(crate::request_metrics::UNKNOWN),
                    &crate::usage_attr::metric_model_label(&snapshot, &model_name),
                    rl_status.rpm_remaining(),
                    rl_status.tpm_remaining(),
                );
            }
            // Correlation / routing headers — debug-only, behind
            // `proxy.expose_debug_headers` (AIBP-Cloud#1917).
            if state.expose_debug_headers {
                if let Ok(v) = axum::http::HeaderValue::try_from(request_id.as_str()) {
                    success.response.headers_mut().insert("x-aibp-call-id", v);
                }
                // `x-aibp-served-by` exposes which routing target served
                // the request — see AIBP-Cloud#410. Only emitted when a
                // routing group was the entry point (direct models would
                // just echo `req.model`, which the body already carries).
                //
                // `HeaderValue::try_from` rejects CR/LF and non-visible
                // ASCII (RFC 7230) — correct from a response-splitting
                // standpoint, but if a routing target's `display_name`
                // carries such bytes the header is silently absent and
                // a customer debugging failover would see the same wire
                // shape as a direct-model response. Surface the rejection
                // in DP logs so operators can rename the offending target.
                if let Some(target) = success.served_by_target.as_deref() {
                    match axum::http::HeaderValue::try_from(target) {
                        Ok(v) => {
                            success
                                .response
                                .headers_mut()
                                .insert("x-aibp-served-by", v);
                        }
                        Err(err) => {
                            tracing::warn!(
                                target_display_name = %target,
                                error = %err,
                                "target display_name is not a valid HTTP header value; \
                                 omitting x-aibp-served-by — rename the target to use \
                                 only visible ASCII (no CR/LF, no non-ASCII characters)"
                            );
                        }
                    }
                }
                // `x-aibp-route` exposes which semantic route matched (#641).
                // Only present for a semantic router that resolved to a route;
                // absent on a fall-through to `default` and on non-semantic
                // requests. Same RFC 7230 header-value guard as above.
                if let Some(route) = success.served_by_route.as_deref() {
                    match axum::http::HeaderValue::try_from(route) {
                        Ok(v) => {
                            success.response.headers_mut().insert("x-aibp-route", v);
                        }
                        Err(err) => {
                            tracing::warn!(
                                route_name = %route,
                                error = %err,
                                "semantic route name is not a valid HTTP header value; \
                                 omitting x-aibp-route — rename the route to use only \
                                 visible ASCII (no CR/LF, no non-ASCII characters)"
                            );
                        }
                    }
                }
            }
            success.response
        }
        Err(failure) => {
            let DispatchFailure {
                model_id: resolved_model_id,
                charge,
                err,
                routing,
            } = failure;
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            // #911 [27]: bound the `model` metric label to the configured set.
            // A pre-resolution failure (model-not-found) carries an arbitrary
            // caller-supplied `model_name` that must never become a Prometheus
            // label (unbounded cardinality). The raw name still flows to the
            // per-request access log + usage events below (bounded by request
            // volume, not label cardinality).
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // Access log: surface the upstream-billed counts when the
            // error fired AFTER the upstream call (output-content-filter
            // block). Pre-upstream errors (input filter, budget,
            // model-not-found) carry no charge — log None there so the
            // line reflects "request never reached the model".
            let (al_prompt, al_completion, al_total) = match charge.as_ref() {
                Some(c) => (
                    Some(u64::from(c.prompt_tokens)),
                    Some(u64::from(c.completion_tokens)),
                    Some(u64::from(c.prompt_tokens) + u64::from(c.completion_tokens)),
                ),
                None => (None, None, None),
            };
            // Routing telemetry lives on the charge for an output-blocked
            // request (the upstream succeeded, then the output guardrail
            // blocked it); otherwise on the failure itself.
            let routing = charge
                .as_ref()
                .map(|c| c.routing.clone())
                .filter(|r| !r.attempts.is_empty())
                .unwrap_or(routing);
            // #890 req-2: record the FAILED request on the same rich request
            // metrics successes use, so a success rate is computable
            // (numerator outcome="success" over a denominator that includes
            // failures — previously these series were success-path-only).
            // AIBP-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            crate::request_metrics::record(
                &state,
                "/v1/chat/completions",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(
                    metric_model.as_ref(),
                    req.is_streaming(),
                    routing.fallback_count() > 0,
                ),
                status,
                elapsed,
            );
            emit_access_log(
                method,
                path,
                status,
                elapsed,
                Some(last_target.provider()).filter(|p| *p != crate::request_metrics::UNKNOWN),
                Some(&model_name),
                Some(&api_key_id),
                al_prompt,
                al_completion,
                al_total,
                &request_id,
                None,
                &routing,
                Some(&err),
                // This branch holds a `ProxyError` and never sees the cache
                // gate, so it has no verdict of its own — `emit_access_log`
                // falls back to the request's attribution cell, which is
                // how a stored body the output guardrail refused still says
                // the cache is what answered it.
                None,
            );
            // `resolved_model_id` is populated by `dispatch` once
            // `req.model` resolves against the snapshot: a direct model's
            // own id, so a guardrail / budget / rate-limit / bridge error
            // after that point still records the model that would have
            // served; empty for a routing / semantic group that failed
            // before selecting a target (its own id prices nothing); an
            // ensemble's id once its members ran. ContentFiltered
            // (guardrail) sets `guardrail_blocked` for the Blocked tab —
            // through the shared predicate every handler now reads, so the
            // family cannot answer this question two different ways
            // (AIBP-Cloud#1428).
            let guardrail_blocked = err.is_guardrail_block();
            let model_id_str = resolved_model_id.as_deref().unwrap_or("");
            // AIBP-Cloud#1013: failed requests carry the (post-mask)
            // request body so a 4xx/5xx can be triaged from the log alone.
            // Same opt-in gate and cap as the success path; 401/403 stay
            // body-less (a 401 here is upstream-auth passthrough — caller
            // 401s are rejected by the auth extractor before any event
            // exists) — the body adds nothing to an authorization
            // failure and callers probing keys shouldn't get their
            // payloads archived.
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
                        &serde_json::to_string(&req).unwrap_or_default(),
                        "",
                        cap as usize,
                    )
                })
            };
            // When every target failed there is no terminal event below —
            // the content rides the last failed attempt instead.
            let content_for_last = if charge.is_none() && !routing.attempts.is_empty() {
                failure_content.take()
            } else {
                None
            };
            // Per #655: emit one zero-token event for each FAILED attempt.
            // `applied_guardrails` (resolved by `dispatch`) is recorded on
            // every attempt so an input-blocked / failed request still
            // reports which guardrails governed it.
            emit_failed_attempts(
                &state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &applied_guardrails,
                &routing.attempts,
                content_for_last,
                // All-failed (no charge): the last failed attempt is the
                // request's terminal emission. With a charge, the
                // billed-then-blocked event below is terminal instead.
                /* terminal_last */
                charge.is_none(),
                &audit,
            );
            // Terminal event:
            //  - output-blocked (charge present): the WINNING attempt was
            //    billed by the upstream then blocked — emit it with the
            //    charge tokens + guardrail_blocked + winner metadata.
            //  - all-targets-failed (charge None, attempts present): every
            //    attempt was already emitted above — nothing more.
            //  - pre-dispatch error (charge None, no attempts): emit a
            //    single terminal event (attempt 0, "initial").
            match charge {
                Some(c) => {
                    let winner = routing.winner();
                    // AIBP-Cloud#790: the billed-then-blocked event is the
                    // winning attempt's — carry its TARGET id.
                    let event_model_id = winner
                        .map(|w| w.target_model_id.as_str())
                        .unwrap_or(model_id_str);
                    // ...and its own latency, for the same reason the success
                    // path uses `winner_latency`: the preceding failed attempts
                    // already emitted theirs.
                    let winner_latency = winner
                        .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                        .unwrap_or(elapsed);
                    let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &c.provider_key_id);
                    emit_usage_event(
                        &state,
                        &snapshot,
                        &pk,
                        &request_id,
                        event_model_id,
                        &model_name,
                        &api_key_id,
                        status,
                        winner_latency,
                        c.prompt_tokens,
                        c.completion_tokens,
                        UsageExtras {
                            cached_prompt_tokens: c.cached_prompt_tokens,
                            cache_write_tokens: c.cache_write_tokens,
                            modality: c.modality,
                            cache_creation_ttl: c.cache_creation_ttl,
                            reasoning_tokens: c.reasoning_tokens,
                            upstream_total_tokens: c.upstream_total_tokens,
                            reasoning_folded_into_completion: c.reasoning_folded_into_completion,
                            cache_creation_tokens: c.cache_creation_tokens,
                            cache_read_tokens: c.cache_read_tokens,
                            usage_estimated: c.usage_estimated,
                            provider_request_id: c.provider_request_id,
                            provider_model_version: c.provider_model_version,
                            service_tier: c.service_tier,
                            finish_reason: c.finish_reason,
                            bypass_reason: c.bypass_reason,
                            cache_status: c.cache_status.as_str().to_string(),
                            // Output-blocked responses were upstream-served,
                            // never cache hits — no layer / similarity.
                            cache_hit_layer: String::new(),
                            cache_similarity: None,
                            cache_hit_saved_input_tokens: 0,
                            cache_hit_saved_output_tokens: 0,
                            upstream_ttft_ms: 0,
                            downstream_latency_ms: crate::attempt::measured_ms(elapsed),
                            attempt_index: winner.map(|w| w.index).unwrap_or(0),
                            attempt_kind: winner.map(|w| w.kind).unwrap_or("initial").to_string(),
                            attempt_model: winner
                                .map(|w| w.target_model.clone())
                                .unwrap_or_default(),
                            // The output guardrail's refusal is what ended
                            // the request, so it names itself like an input
                            // refusal does.
                            error_class: crate::attempt::error_class(&err).to_string(),
                            error_message: crate::attempt::gateway_error_message(&err),
                            // The chain governed the request even though it
                            // ultimately blocked on the output filter.
                            applied_guardrails: applied_guardrails.clone(),
                            // Input-side masking happened before the output
                            // block — the audit trail keeps it.
                            redacted_entity_counts: redaction_counts.clone(),
                            guardrail_monitor_hits: monitor_hits.clone(),
                        },
                        /* cost_usd */ 0.0,
                        guardrail_blocked,
                        &client,
                        failure_content.take(),
                        /* terminal */ true,
                        // Billed-then-blocked: the upstream answered.
                        /* dispatched */
                        true,
                        &audit,
                    );
                }
                None if routing.attempts.is_empty() => {
                    let terminal_index = crate::attribution::next_attempt_index();
                    emit_usage_event(
                        &state,
                        &snapshot,
                        &crate::usage_attr::ResolvedPk::unresolved(),
                        &request_id,
                        model_id_str,
                        &model_name,
                        &api_key_id,
                        status,
                        elapsed,
                        /* prompt_tokens */ 0,
                        /* completion_tokens */ 0,
                        UsageExtras {
                            // An ensemble's failure exits have already
                            // emitted their panel (and judge) rows, which
                            // record no routing attempt; this row follows
                            // them, and like every other synthesized row
                            // that follows attempt rows it names no kind.
                            attempt_index: terminal_index,
                            attempt_kind: if terminal_index == 0 { "initial" } else { "" }
                                .to_string(),
                            // Bounded ProxyError class so the dashboard can
                            // show why the request never reached an upstream.
                            error_class: crate::attempt::error_class(&err).to_string(),
                            error_message: crate::attempt::gateway_error_message(&err),
                            // Input-blocked / pre-upstream errors still record
                            // the resolved guardrail chain (empty if it failed
                            // before resolution).
                            applied_guardrails: applied_guardrails.clone(),
                            // Input masking may have fired before the failure.
                            redacted_entity_counts: redaction_counts.clone(),
                            guardrail_monitor_hits: monitor_hits.clone(),
                            // Read off the audit handle rather than
                            // `dispatch`'s local: a failure unwinds through
                            // `DispatchFailure`, which never carried the
                            // bypass, so a request that failed open and then
                            // errored used to report an empty reason.
                            bypass_reason: crate::usage_attr::bypass_reason(&audit),
                            ..UsageExtras::default()
                        },
                        /* cost_usd */ 0.0,
                        guardrail_blocked,
                        &client,
                        failure_content.take(),
                        /* terminal */ true,
                        // Pre-dispatch failure: no upstream was contacted;
                        // `elapsed` is handler time, not an upstream call.
                        /* dispatched */
                        false,
                        &audit,
                    );
                }
                None => {
                    // All attempts failed; each was emitted above (the last
                    // one carrying the captured request body — and, per
                    // AIBP-Cloud#1279, the trace's terminal spans).
                }
            }
            err.into_response()
        }
    }
}

/// Everything needed to populate post-call telemetry for a successful
/// request. For streaming we don't yet have token totals, so those are
/// `None` and `total_tokens` stays at 0.
struct Success {
    response: Response,
    provider: String,
    /// The `model_id` the event reports when no winning attempt names a
    /// target. A cache hit sets the addressed entry's dispatchable id
    /// (empty for a routing / semantic group); an ensemble its own id. The
    /// upstream paths set the entry's id, which their winner overrides.
    model_id: String,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    /// True when the token counters were filled by the local estimator
    /// because the upstream response carried no usage block
    /// (AIBP-Cloud#1074). Lands on `UsageEvent::usage_estimated`.
    usage_estimated: bool,
    /// Provider-specific cache + reasoning token counters. Default 0
    /// for providers that don't expose them; cp-api falls back to the
    /// standard prompt / completion rate when these are 0.
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aibp_gateway::ModalityTokens,
    cache_creation_ttl: aibp_gateway::CacheCreationTtl,
    reasoning_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    /// Recorded-usage counterparts of the folded fields above; see
    /// `UsageStats::upstream_total_tokens` / `reasoning_folded_into_completion`.
    upstream_total_tokens: u32,
    reasoning_folded_into_completion: u32,
    /// Provider response `id` (OpenAI chat.completion.id or Anthropic
    /// message id) — empty when the cached path served the request
    /// (re-using a stored response's id would mislead reconciliation).
    provider_request_id: String,
    /// Resolved model the provider actually billed. On a cache HIT it is
    /// the model the ORIGINAL upstream reported for the stored body — the
    /// producer — not anything about this request.
    provider_model_version: String,
    /// The tier the upstream reported it served on; see
    /// `UsageEvent::service_tier`.
    service_tier: Option<String>,
    provider_key_id: String,
    upstream_model: String,
    /// finish_reason / stop_reason as the upstream returned it. Empty
    /// for streaming (no terminal event yet) and cache hits.
    finish_reason: String,
    /// Cost computed via the per-key Budget's pricing table, in USD.
    /// 0.0 when no budget is configured for the key.
    cost_usd: f64,
    /// Set when at least one guardrail returned `Bypass` (remote-API
    /// guardrail upstream unreachable + `fail_open=true`). The first
    /// bypass reason wins. Goes onto `usage_events.guardrail_bypassed_reason`
    /// so a compliance audit can see what slipped past during a Bedrock
    /// outage. `None` when nothing was bypassed.
    ///
    /// A Block does not clear it: an input hook that failed open on a
    /// prompt the provider then answered is still a bypass, whatever the
    /// output hook went on to decide — which is why the billed-then-blocked
    /// event carries this through `UpstreamCharge`.
    ///
    /// Threaded here rather than read back off the audit handle — which is
    /// where every other handler gets it — because the per-attempt and
    /// ensemble sub-call emitters are handed the value captured EARLIER in
    /// the request, which a request-scoped snapshot cannot express. The two
    /// agree by construction: both are the first `Bypass` the chain folded.
    bypass_reason: Option<String>,
    /// Cache outcome for this request. `disabled` when no enabled
    /// cache_policy is in snapshot for the env; `miss` when the cache
    /// was consulted but no entry matched; `hit` when a stored entry
    /// served the response. Lands on `usage_events.cache_status` for
    /// the dashboard's /logs column. See `aibp-core::CachePolicy`
    /// (Stage 2) and `aibp-cache::Cache` for the source of truth.
    cache_status: CacheStatus,
    /// On a cache hit, the matching layer that served it. `None` on
    /// every other outcome. Lands on `usage_events.cache_hit_layer`.
    cache_hit_layer: Option<CacheHitLayer>,
    /// On a semantic cache hit, the request↔entry cosine similarity.
    /// `None` otherwise. Lands on `usage_events.cache_similarity`.
    cache_similarity: Option<f32>,
    /// True when telemetry emission is wired into the SSE stream's
    /// on_complete callback (streaming path). The top-level handler
    /// must NOT call `emit_usage_event` again — that would emit one
    /// event with all-zero tokens at handler return on top of the real
    /// one from stream completion. Always false for non-streaming
    /// paths (handler emits inline with `success.prompt_tokens` etc.).
    telemetry_handled_by_stream: bool,
    /// On a cache HIT, the prompt + completion tokens of the cached
    /// response — the work the upstream would have repeated had the
    /// cache not served the request. Both 0 on miss / disabled. cp-api
    /// multiplies these by its pricing catalog to derive
    /// `cost_saved_usd` on ingestion (matches the existing `cost_usd`
    /// pattern: DP records tokens, cp-api owns pricing). See #88.
    cache_hit_saved_input_tokens: u32,
    cache_hit_saved_output_tokens: u32,
    /// Display name of the routing target that actually served this
    /// request (AIBP-Cloud#410). Surfaces in the `x-aibp-served-by`
    /// response header (when `proxy.expose_debug_headers` is enabled) so
    /// callers can tell which target inside a routing group won the
    /// failover loop.
    ///
    /// `None` in two cases:
    ///   - Direct (non-routing) model — `display_name` of the served
    ///     target equals `req.model`, so the header would be redundant.
    ///   - Cache hit — we don't know which target produced the stored
    ///     response. Re-stamping a stale name would lie.
    ///
    /// Streaming routing responses still set this to the selected target.
    /// The streaming path attempts only that target and does not fail over
    /// mid-stream, but the header remains useful because callers asked for
    /// the routing group's display name.
    served_by_target: Option<String>,
    /// Name of the semantic route that matched this request (#641).
    /// Surfaces in the `x-aibp-route` response header (when
    /// `proxy.expose_debug_headers` is enabled) so callers can see which
    /// intent the router resolved to. `None` for non-semantic
    /// requests and for a semantic request that fell through to `default`.
    served_by_route: Option<String>,
    routing: RoutingTelemetry,
    /// Captured request/response content for the observability fan-out, built
    /// (gated on the snapshot's content-capturing exporters) where the request
    /// and upstream response are both in scope. `None` when no exporter
    /// captures content, and on the streaming path (filled at stream end). It
    /// is forwarded only to `fan_out`, never to the CP telemetry sink.
    captured_content: Option<CapturedContent>,
}

/// Cache decision attached to every successful request. Wire shape
/// (lowercase string) is what cp-api persists in
/// `dpmgr_usage_events.cache_status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheStatus {
    /// No enabled cache policy in snapshot — gate skipped the lookup.
    /// Stage 3 will refine this to "no policy matched applies_to".
    Disabled,
    /// Cache consulted, no entry matched. The successful upstream
    /// response is stored on the way out so future identical requests
    /// hit. Maps to `x-aibp-cache: miss` on the response header.
    Miss,
    /// Cache consulted, entry returned without an upstream call. Maps
    /// to `x-aibp-cache: hit` on the response header.
    Hit,
    /// The gate was open but the caller sent `Cache-Control: no-cache`,
    /// so the read path was skipped and the upstream served the
    /// request. Maps to `x-aibp-cache: bypass` on the response header.
    Bypass,
}

impl CacheStatus {
    /// Lowercase wire string the DP ships to cp-api in `cache_status`.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            CacheStatus::Disabled => "disabled",
            CacheStatus::Miss => "miss",
            CacheStatus::Hit => "hit",
            CacheStatus::Bypass => "bypass",
        }
    }
}

/// Which matching layer served a cache hit. Surfaced on the
/// [`CACHE_LAYER_HEADER`] response header and the usage event's
/// `cache_hit_layer` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheHitLayer {
    /// The exact-fingerprint (L1) layer: a byte-identical request.
    Exact,
    /// The embedding-similarity (L2) layer: a semantically similar
    /// request cleared the policy's threshold.
    Semantic,
}

impl CacheHitLayer {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            CacheHitLayer::Exact => "exact",
            CacheHitLayer::Semantic => "semantic",
        }
    }
}

/// Request-side `Cache-Control` directives the gate honors (per-request
/// bypass): `no-cache` skips the read path but still stores the fresh
/// response; `no-store` suppresses the write. Anything else in the
/// header is ignored.
#[derive(Debug, Clone, Copy, Default)]
struct CacheControlDirectives {
    no_cache: bool,
    no_store: bool,
}

fn cache_control_directives(headers: &axum::http::HeaderMap) -> CacheControlDirectives {
    let mut out = CacheControlDirectives::default();
    for value in headers.get_all(axum::http::header::CACHE_CONTROL) {
        let Ok(s) = value.to_str() else { continue };
        for token in s.split(',') {
            // Token match only — RFC 9111 request directives we honor
            // carry no arguments, and an argument form (`no-cache=...`)
            // deliberately does NOT match rather than over-matching.
            let token = token.trim();
            if token.eq_ignore_ascii_case("no-cache") {
                out.no_cache = true;
            } else if token.eq_ignore_ascii_case("no-store") {
                out.no_store = true;
            }
        }
    }
    out
}

/// Everything the semantic (L2) layer needs for this request, resolved
/// once at the gate: the store for the policy's backend, the policy's
/// semantic config, the resolved embedding model, the candidate
/// partition, and the canonical request text to embed. Built only when
/// the matched policy configures semantic matching, the embedding model
/// resolves, AND the request is embeddable — `None` runs the policy
/// exact-only.
struct SemanticGateCtx {
    store: Arc<dyn SemanticCacheStore>,
    cfg: SemanticCacheConfig,
    /// Resolved at gate time so the partition can carry the embedding
    /// model's identity, and so a dangling reference is one metric'd
    /// warn instead of a per-lookup surprise.
    embed_entry: Arc<aibp_core::ResourceEntry<aibp_core::Model>>,
    policy_id: String,
    policy_name: String,
    generation: u32,
    /// Candidate partition: the request scope fingerprint PLUS the
    /// embedding model's resource id + dimensions. Vectors from two
    /// different embedding models live in unrelated spaces — cosine
    /// across them is meaningless — so swapping a policy's
    /// `embedding_model` (even at equal dimensions) must orphan the old
    /// entries rather than compare against them.
    scope_fp: String,
    text: String,
}

/// Embed the request text for the cache's semantic layer. `None` on any
/// failure — the cache is an optimization layer, so a broken embedding
/// path degrades to an ordinary miss instead of failing the request.
async fn cache_semantic_embed(
    state: &ProxyState,
    snapshot: &AibpSnapshot,
    sem: &SemanticGateCtx,
    request_id: &str,
) -> Option<Vec<f32>> {
    let started = Instant::now();
    let texts = [sem.text.clone()];
    // Same deadline chain as the semantic router's embed call: the
    // policy knob wins, then the embedding model's own `timeout`, then
    // the deployment default — a hung embedding upstream must not stall
    // the cache gate unbounded either.
    let embed_deadline = sem.cfg.embedding_timeout().or_else(|| {
        crate::routing::effective_timeouts(&sem.embed_entry.value, None, state.default_timeouts)
            .request
    });
    match crate::semantic::embed_texts(
        &state.hub,
        snapshot,
        &sem.embed_entry,
        embed_deadline,
        request_id,
        aibp_obs::GatewayEmbeddingPurpose::SemanticCache,
        &texts,
    )
    .await
    {
        Ok(vectors) => {
            state
                .metrics
                .record_cache_semantic_embed(&sem.policy_name, started.elapsed());
            vectors.into_iter().next()
        }
        Err(err) => {
            tracing::warn!(
                target: "aibp::cache",
                policy_name = %sem.policy_name,
                error = %crate::semantic::embed_failure_text(&err),
                "cache semantic embedding call failed; request proceeds uncached",
            );
            state
                .metrics
                .record_cache_semantic_embed_failure(&sem.policy_name, "embed");
            None
        }
    }
}

/// Which half of the cache subsystem a degradation belongs to. They fail
/// and recover independently, and only the semantic half costs an
/// embedding call, so they are reported separately.
#[derive(Clone, Copy)]
enum CacheHalf {
    Exact,
    Semantic,
}

/// True when this failure is the FIRST of an outage, so the caller logs
/// it at WARN and the rest of the outage at debug. How hard and how long
/// the backend is failing is `aibp_redis_failures_total{operation}`; the
/// log line only has to say that it started.
///
/// `backend` is the matched policy's, and only `redis` participates. A
/// memory-backed policy shares neither the connection nor the failure
/// mode, and it essentially cannot fail — so counting its successes
/// would re-arm the latch on every such request and bring the per-request
/// flood straight back in a deployment that runs both kinds of policy.
fn note_cache_failed(state: &ProxyState, backend: Option<CacheBackend>, half: CacheHalf) -> bool {
    let (Some(CacheBackend::Redis), Some(backends)) = (backend, state.cache.as_ref()) else {
        return true;
    };
    match half {
        CacheHalf::Exact => backends.note_exact_failure(),
        CacheHalf::Semantic => backends.note_semantic_failure(),
    }
}

/// Re-arm [`note_cache_failed`], so a LATER outage is reported again.
fn note_cache_ok(state: &ProxyState, backend: Option<CacheBackend>, half: CacheHalf) {
    let (Some(CacheBackend::Redis), Some(backends)) = (backend, state.cache.as_ref()) else {
        return;
    };
    match half {
        CacheHalf::Exact => backends.note_exact_success(),
        CacheHalf::Semantic => backends.note_semantic_success(),
    }
}

/// Read path of the cache gate: exact (L1) lookup first, then — on an
/// exact miss, when the policy configures it — the semantic (L2)
/// similarity lookup. A semantic hit backfills the exact layer so the
/// same wording takes the cheap L1 path next time.
///
/// `semantic_embedding` hands the L2 request embedding back to the
/// caller on a miss, so the post-upstream write reuses it instead of
/// paying a second embedding call.
#[allow(clippy::too_many_arguments)]
async fn resolve_cache_hit(
    state: &ProxyState,
    snapshot: &AibpSnapshot,
    cache: &Arc<dyn Cache>,
    key: &str,
    ttl: Option<Duration>,
    semantic_gate: Option<&SemanticGateCtx>,
    request_id: &str,
    semantic_embedding: &mut Option<Vec<f32>>,
    policy_backend: Option<CacheBackend>,
) -> Option<(ChatResponse, CacheHitLayer, Option<f32>)> {
    match cache.get(key).await {
        Ok(Some(cached)) => {
            note_cache_ok(state, policy_backend, CacheHalf::Exact);
            return Some((cached, CacheHitLayer::Exact, None));
        }
        Ok(None) => note_cache_ok(state, policy_backend, CacheHalf::Exact),
        // Once per outage, not once per request: the count lives on
        // `aibp_redis_failures_total`, and a cache Redis can now stay
        // unreachable from boot onwards.
        Err(err) if note_cache_failed(state, policy_backend, CacheHalf::Exact) => {
            tracing::warn!(error = %err, key = %key, "cache lookup failed");
        }
        Err(err) => {
            tracing::debug!(error = %err, key = %key, "cache lookup failed");
        }
    }
    let sem = semantic_gate?;
    let vector = cache_semantic_embed(state, snapshot, sem, request_id).await?;
    match sem
        .store
        .lookup(
            &sem.policy_id,
            sem.generation,
            &sem.scope_fp,
            &vector,
            sem.cfg.threshold,
        )
        .await
    {
        Ok(Some(hit)) => {
            // A hit is a success too: without this a semantic cache that
            // recovered and went straight to serving hits would leave the
            // latch set, and the NEXT outage's first failure would report
            // at debug.
            note_cache_ok(state, policy_backend, CacheHalf::Semantic);
            // Backfill TTL is capped at the matched entry's own
            // remaining lifetime: a paraphrase near expiry must not
            // grant the stored response a fresh full TTL, or repeated
            // paraphrases could keep stale data alive indefinitely.
            let remaining = hit
                .expires_at
                .saturating_duration_since(std::time::Instant::now());
            let backfill_ttl = ttl.map(|t| t.min(remaining)).unwrap_or(remaining);
            if !backfill_ttl.is_zero() {
                // The backfill is an exact-half write, so it reports
                // under the exact latch like the other two.
                match cache
                    .put_with_ttl(key, hit.response.clone(), backfill_ttl)
                    .await
                {
                    Ok(()) => note_cache_ok(state, policy_backend, CacheHalf::Exact),
                    Err(err) if note_cache_failed(state, policy_backend, CacheHalf::Exact) => {
                        tracing::warn!(error = %err, key = %key, "cache backfill write failed");
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, key = %key, "cache backfill write failed");
                    }
                }
            }
            // 4-dp similarity everywhere it surfaces (header, usage
            // event) so the stored value matches what callers see.
            let similarity = (hit.similarity * 10_000.0).round() / 10_000.0;
            Some((hit.response, CacheHitLayer::Semantic, Some(similarity)))
        }
        Ok(None) => {
            note_cache_ok(state, policy_backend, CacheHalf::Semantic);
            *semantic_embedding = Some(vector);
            None
        }
        Err(err) => {
            if note_cache_failed(state, policy_backend, CacheHalf::Semantic) {
                tracing::warn!(
                    target: "aibp::cache",
                    policy_name = %sem.policy_name,
                    error = %err,
                    "semantic cache lookup failed",
                );
            } else {
                tracing::debug!(
                    target: "aibp::cache",
                    policy_name = %sem.policy_name,
                    error = %err,
                    "semantic cache lookup failed",
                );
            }
            state
                .metrics
                .record_cache_semantic_store_failure(&sem.policy_name, "lookup");
            // The embedding is still good — keep it for the write path.
            *semantic_embedding = Some(vector);
            None
        }
    }
}

/// Text of the latest user turn, used as the semantic-routing query.
/// Walks `messages` in reverse and returns the first `role: "user"`
/// message's text. `ChatMessage::content` already carries the
/// concatenated text of multimodal content blocks, so this also covers
/// vision/array-shaped messages (non-text blocks are skipped upstream).
/// Generated output text for the token-estimation fallback
/// (AIBP-Cloud#1074) — the non-streaming analog of the stream loop's
/// `est_output_text` accumulation: message content + reasoning +
/// tool-call name/argument text. Only built when estimation runs.
pub(crate) fn estimation_output_text(resp: &aibp_gateway::ChatResponse) -> String {
    let mut out = String::new();
    // Every choice was generated, and is billed.
    for message in resp.messages() {
        out.push_str(&message.content_str());
        if let Some(s) = message.reasoning_text() {
            out.push_str(&s);
        }
        let calls = message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|tc| tc.get("function"))
            .chain(message.extra.get("function_call"));
        for f in calls {
            if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                out.push_str(n);
            }
            if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                out.push_str(a);
            }
        }
    }
    out
}

/// Token-estimation fallback for a non-streaming `/v1/chat/completions`
/// response (AIBP-Cloud#1074): the token counters the upstream never
/// reported, counted locally. Per counter, so a number it did report
/// always stands. Returns `(prompt, completion, estimated)`.
fn estimate_missing_chat_usage(
    resp: &aibp_gateway::ChatResponse,
    upstream_model: &str,
    req: &ChatFormat,
) -> (u32, u32, bool) {
    let (p, c) = (resp.usage.prompt_tokens, resp.usage.completion_tokens);
    if p != 0 && c != 0 {
        return (p, c, false);
    }
    let est = crate::token_estimate::Estimator::new(
        upstream_model,
        crate::token_estimate::PromptInput::Chat(Box::new(req.clone())),
    );
    let filled =
        crate::token_estimate::fill_missing(&est, p, c, Some(&estimation_output_text(resp)));
    (
        filled.prompt_tokens,
        filled.completion_tokens,
        filled.estimated,
    )
}

/// Carry the locally-estimated counters onto the response body the client
/// receives, so the client-visible `usage` and the usage record are one
/// number: a caller told `completion_tokens: 0` for a reply it can read
/// has no way to reconcile that with what the dashboard bills. The
/// estimate is reported in the ordinary usage shape — there is no
/// client-facing marker saying it was estimated, and `usage_estimated` on
/// the usage record stays the way to tell.
///
/// Applied at the client exit, and that placement carries two guarantees
/// the call site cannot state for itself. It runs AFTER the cache write,
/// so a cache entry stores what the UPSTREAM reported and a hit re-derives
/// the estimate from its own request instead of replaying these numbers as
/// the provider's — losing `usage_estimated` on every hit row. And it runs
/// AFTER the quota total, which keeps reading the upstream's own
/// `total_tokens` through `cache_inclusive_total`, so nothing about what
/// is billed changes: a provider counting overhead we cannot see is still
/// not corrected downward.
///
/// The bridged `/v1/messages` and `/v1/responses` exits fill the same way,
/// for the same reason. Their NATIVE passthrough paths deliberately do
/// not — the dividing line is whether the gateway serialises the body
/// itself or relays the provider's bytes verbatim.
fn apply_estimated_usage(
    usage: &mut aibp_gateway::chat::UsageStats,
    prompt_tokens: u32,
    completion_tokens: u32,
) {
    usage.prompt_tokens = prompt_tokens;
    usage.completion_tokens = completion_tokens;
    // A total reported beside a counter that was zero describes numbers
    // the client is no longer being told, so it no longer adds up. Zeroing
    // it makes the projection derive prompt + completion — the arithmetic
    // it uses when no total was reported at all, and the rule the bridged
    // `/v1/responses` exit already applies.
    usage.total_tokens = 0;
}

/// #1074 ensemble sub-call token fallback. A sub-call backend (a panel
/// member, or the judge) that reports no usage would otherwise record
/// silent zeros; estimate the prompt from that sub-call's own request
/// (`req`: the client request for a panel member — every member shares the
/// inbound messages — or the synthesis request for the judge) and the
/// completion from the sub-call's answer text. `model` is the sub-call's
/// resolved **upstream** model (not the operator alias) so the tokenizer
/// encoding matches the real backend, consistent with the direct and
/// streaming-judge paths. Returns `(prompt, completion, usage_estimated)`
/// under the #794 or-semantics: a non-zero upstream value always wins,
/// estimation fills only zeros. One helper so every sub-call emit site
/// (non-streaming panel + judge, streaming panel) can't drift apart.
fn estimate_subcall_tokens(
    req: impl FnOnce() -> ChatFormat,
    model: &str,
    usage: &aibp_gateway::chat::UsageStats,
    output_text: &str,
) -> (u32, u32, bool) {
    if usage.prompt_tokens != 0 && usage.completion_tokens != 0 {
        return (usage.prompt_tokens, usage.completion_tokens, false);
    }
    let est = crate::token_estimate::Estimator::new(
        model,
        crate::token_estimate::PromptInput::Chat(Box::new(req())),
    );
    let filled = crate::token_estimate::fill_missing(
        &est,
        usage.prompt_tokens,
        usage.completion_tokens,
        Some(output_text),
    );
    (
        filled.prompt_tokens,
        filled.completion_tokens,
        filled.estimated,
    )
}

/// Preserve any provider-reported overhead while ensuring Anthropic-shaped
/// cache counters, which sit beside input tokens, are included in the
/// canonical total used for quotas and Prometheus.
fn cache_inclusive_total(
    reported_total: u64,
    prompt_tokens: u32,
    completion_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
) -> u64 {
    reported_total.max(crate::usage_attr::total_tokens_with_cache(
        prompt_tokens,
        completion_tokens,
        cache_creation_tokens,
        cache_read_tokens,
    ))
}

#[derive(Clone)]
pub(crate) struct EffectiveSubcallUsage {
    pub(crate) usage: aibp_gateway::chat::UsageStats,
    pub(crate) estimated: bool,
}

/// Resolve one ensemble sub-call's final accounting once, then share it
/// between its UsageEvent, request-level Prometheus aggregate, and quota
/// commit. The client-facing response still carries only upstream-reported
/// usage; local estimates remain telemetry-only.
pub(crate) fn effective_subcall_usage(
    req: impl FnOnce() -> ChatFormat,
    model: &str,
    reported: &aibp_gateway::chat::UsageStats,
    output_text: &str,
) -> EffectiveSubcallUsage {
    let (prompt_tokens, completion_tokens, estimated) =
        estimate_subcall_tokens(req, model, reported, output_text);
    let mut usage = reported.clone();
    usage.prompt_tokens = prompt_tokens;
    usage.completion_tokens = completion_tokens;
    usage.total_tokens = cache_inclusive_total(
        u64::from(reported.total_tokens),
        prompt_tokens,
        completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    )
    .min(u64::from(u32::MAX)) as u32;
    EffectiveSubcallUsage { usage, estimated }
}

fn last_user_message_text(req: &ChatFormat) -> Option<String> {
    req.messages
        .iter()
        .rev()
        .find(|m| m.role == aibp_gateway::Role::User)
        .and_then(|m| m.text().map(std::borrow::Cow::into_owned))
}

/// Compute the value of [`Success::served_by_target`] for a request.
///
/// Centralises the "should we surface routing identity?" policy so
/// the same rule applies on every dispatch branch (non-streaming
/// success, streaming success, cache hit). The rule is:
///
/// - Routing-group request **and** an attempt won → `Some(target)`.
/// - Anything else (direct model, no winner, cache hit) → `None`.
///
/// `None` is the wire signal "this was not a routing request" — the
/// `x-aibp-served-by` response header (sent only with
/// `proxy.expose_debug_headers`) is emitted only when the returned
/// `Option` is `Some`, so its presence alone tells callers that
/// failover routing fired. Direct-model responses must never
/// carry the header.
fn served_by_target_for_routing(
    is_routing_request: bool,
    served_target: Option<String>,
) -> Option<String> {
    if is_routing_request {
        served_target
    } else {
        None
    }
}

#[cfg(test)]
mod served_by_target_tests {
    use super::served_by_target_for_routing;

    #[test]
    fn direct_model_returns_none_even_when_a_target_was_captured() {
        // A direct model still walks the attempt loop (with one
        // candidate), so `served_target` may be `Some`. The routing
        // flag is what gates header emission — direct models must
        // never carry `x-aibp-served-by`.
        assert_eq!(
            served_by_target_for_routing(false, Some("gpt-4-direct".into())),
            None,
        );
    }

    #[test]
    fn direct_model_with_no_target_is_none() {
        assert_eq!(served_by_target_for_routing(false, None), None);
    }

    #[test]
    fn routing_request_passes_winning_target_through() {
        assert_eq!(
            served_by_target_for_routing(true, Some("healthy-target".into())),
            Some("healthy-target".into()),
        );
    }

    #[test]
    fn routing_request_with_no_winner_is_none() {
        // All targets failed: header omitted. The caller is already
        // surfacing an error response; routing identity is moot.
        assert_eq!(served_by_target_for_routing(true, None), None);
    }
}

/// Returns `Ok(Success)` on the happy path, or `Err((resolved_model_id, err))`
/// where `resolved_model_id` is `Some(id)` once the request's `req.model`
/// has been resolved against the snapshot, and `None` for errors that
/// fire before resolution (empty messages, ModelNotFound). The caller
/// surfaces this id on the failure-path telemetry event so the
/// dashboard's `/logs` page can show the model that was targeted by a
/// guardrail-blocked / budget-exceeded / bridge-failed request.
/// Upstream-billed token counts attached to dispatch errors that fired
/// AFTER the upstream call already responded. Today this is populated
/// only on the output-content-filter block path: the gateway received a
/// full upstream response (which the provider has already charged for),
/// then the output guardrail decided to block delivery to the client.
/// The customer is still on the hook for those tokens, so the charge
/// flows up to the handler so its `usage_events` row reflects the bill.
///
/// `None` on every other error path — input-filter blocks, budget
/// failures, rate-limit rejections, model-not-found, etc. all happen
/// BEFORE any upstream call and the customer pays nothing.
struct UpstreamCharge {
    /// UUID of the resolved ProviderKey. Threaded through so
    /// `emit_usage_event` can look up `telemetry_tags` even on the
    /// output-guardrail-block path (where dispatch reached the
    /// upstream and billed the request). Empty if for some reason the
    /// charge was assembled without a known PK.
    provider_key_id: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// True when the counters above were filled by the local estimator
    /// (AIBP-Cloud#1074) — the billed-then-blocked upstream response
    /// carried no usage block.
    usage_estimated: bool,
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aibp_gateway::ModalityTokens,
    cache_creation_ttl: aibp_gateway::CacheCreationTtl,
    reasoning_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    upstream_total_tokens: u32,
    reasoning_folded_into_completion: u32,
    provider_request_id: String,
    provider_model_version: String,
    service_tier: Option<String>,
    finish_reason: String,
    /// First bypass reason observed on this request (input or output
    /// guardrail returned `Bypass` because a remote-API guardrail was
    /// unreachable + `fail_open=true`). Empty string = no bypass.
    /// Carried so the output-block telemetry surfaces "this blocked
    /// request had a degraded input check" — without this, an operator
    /// auditing a guardrail bypass would only see the bypass on
    /// successfully-served requests, never on output-blocked ones.
    bypass_reason: String,
    /// Cache outcome decided BEFORE the output guardrail ran. The
    /// dashboard's cache-status filter counts misses vs disabled vs
    /// hits — without forwarding it on the output-block path the
    /// blocked-but-billed request is mis-bucketed as "no cache decision".
    cache_status: CacheStatus,
    routing: RoutingTelemetry,
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    auth: &AuthenticatedKey,
    // `&mut` so mask-action PII guardrails (#932) can rewrite the request
    // text in place before it reaches semantic routing, the cache key, or
    // the upstream.
    req: &mut ChatFormat,
    request_id: &str,
    started: Instant,
    client: &ClientContext,
    // Out-param: filled with the resolved chain's `{kind, hook}` set as soon
    // as the guardrail chain is resolved, so the caller can attach it to the
    // telemetry event on BOTH the success and error (guardrail-block) paths
    // without threading a field through every `Success`/`DispatchFailure`
    // construction site. Stays empty for requests rejected before resolution.
    applied_out: &mut Vec<AppliedGuardrail>,
    // Out-param: per-detector PII mask counts (#932), same lifecycle as
    // `applied_out`. Input-side counts land here as soon as the request is
    // rewritten; the non-streaming output side merges in later. Streaming
    // output counts travel via `StreamCompletion` instead (the event is
    // emitted at end-of-stream).
    redactions_out: &mut crate::redact::RedactionCounts,
    // Out-param: monitor-mode guardrail observations (AIBP-Cloud#562),
    // same lifecycle as `redactions_out`.
    monitor_hits_out: &mut Vec<aibp_core::GuardrailMonitorHit>,
    // Out-param: the request's ENFORCE-mode audit handle (AIBP-Cloud#1330),
    // same lifecycle as `applied_out` — and filled at the same line, for the
    // same reason: the concrete chain is about to be erased to
    // `Arc<dyn Guardrail>`, which carries neither `applied()` nor the log.
    audit_out: &mut crate::usage_attr::GuardrailAudit,
) -> Result<Success, DispatchFailure> {
    if req.messages.is_empty() {
        // Refused ahead of model resolution, but a resolvable name still
        // reports the model it addressed, like every later refusal.
        let model_id = crate::model_resolve::resolve_model(snapshot, &req.model)
            .map(|entry| crate::model_resolve::dispatchable_entry_id(&entry).to_string());
        return Err(DispatchFailure::new(
            model_id,
            None,
            ProxyError::InvalidRequest("messages array must not be empty".into()),
        ));
    }

    // Largest content cap any enabled content-capturing exporter wants, or
    // `None` when none do — computed once so each response path (cache hit /
    // upstream) only captures when an exporter actually consumes it.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );
    let virtual_entry =
        crate::model_resolve::resolve_model(snapshot, &req.model).ok_or_else(|| {
            DispatchFailure::new(None, None, ProxyError::ModelNotFound(req.model.clone()))
        })?;
    let model_id = virtual_entry.id.clone();

    // Every error from here on — and a response-cache hit — carries the
    // `model_id` its event reports when no attempt answers for it: the
    // entry's own id when the caller addressed a direct model, empty for a
    // group — before a target is selected nothing dispatchable was
    // involved, and once one is, the attempt rows name it.
    // Pre-upstream errors carry `None` for the charge — by definition
    // they fire before any provider billing happens. The output-filter
    // path below is the only site that builds a `Some(UpstreamCharge)`
    // (manually, not via this helper).
    let unattempted_model_id =
        crate::model_resolve::dispatchable_entry_id(&virtual_entry).to_string();
    let with_model =
        |e: ProxyError| DispatchFailure::new(Some(unattempted_model_id.clone()), None, e);

    if !auth.key().can_access(snapshot, &req.model) {
        return Err(with_model(ProxyError::ModelForbidden(req.model.clone())));
    }

    // Client-IP allowlist gate (#557): reject before any guardrail / upstream
    // work when the resolved source IP is outside the model's allowed_cidrs.
    crate::dispatch::check_ip_access(&virtual_entry.value, &client.source_ip)
        .map_err(with_model)?;

    // Resolve the per-request guardrail chain from the index.
    // Done once here; `resolved_chain` is reused for both the input
    // check below, the output check later, and the streaming output
    // guardrail context.
    let guardrail_ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved = state.guardrail_index.resolve(&guardrail_ctx);
    // Capture the applied `{kind, hook}` set before the concrete chain is
    // erased to `Arc<dyn Guardrail>` (the trait has no `applied()`). Fill the
    // caller's out-param so the failure path can surface it too, and keep a
    // local copy for the streaming on_complete closure below.
    let applied_guardrails = resolved.applied().to_vec();
    *applied_out = applied_guardrails.clone();
    // Taken HERE for the same reason `applied()` is: below, the concrete
    // chain is erased to `Arc<dyn Guardrail>`, which has no `audit_log()`
    // (AIBP-Cloud#1330 / #1024). The semantic guardrail rides the
    // resolved chain as an ordinary `kind: "semantic"` row (#1363) —
    // the MVP-era env-injected re-wrap that used to lose this handle is
    // gone.
    *audit_out = resolved.audit_log();
    let resolved_chain: std::sync::Arc<dyn aibp_guardrails::Guardrail> =
        std::sync::Arc::new(resolved);

    // Input guardrails. Run before reservation so a blocked prompt
    // doesn't burn an RPM slot — content-policy refusals shouldn't
    // count against quota. Bypass (remote-API guardrail unavailable
    // + fail_open=true) doesn't short-circuit; the reason is stashed
    // and attached to the telemetry event when the request finishes.
    let mut bypass_reason: Option<String> = None;
    // Split moderation: local/blob members check first (on the original
    // text), then the segment pass runs the Bedrock call and writes
    // ANONYMIZE masks back into `req` (#932 bedrock follow-up).
    let (input_verdict, hits) = resolved_chain.check_input_non_segment_observed(req).await;
    monitor_hits_out.extend(hits);
    // The segment walker below borrows `req` mutably, so the addressed
    // model the check pass just read from `req.model` is taken first.
    let addressed_model = req.model.clone();
    let signed_reasoning = crate::redact::chat_signed_reasoning_texts(req);
    let input_verdict = crate::redact::moderate_body_scanning(
        resolved_chain.as_ref(),
        crate::redact::Direction::Input,
        Some(addressed_model.as_str()),
        input_verdict,
        redactions_out,
        monitor_hits_out,
        signed_reasoning,
        |g| crate::redact::redact_chat_format(g, req),
    )
    .await;
    match input_verdict {
        GuardrailVerdict::Allow => {}
        GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } => {
            // The verdict's `reason` carries matched-pattern detail
            // (e.g. `"input blocked by literal \"forbidden-token\""`).
            // Keep it for operator logs but DO NOT propagate it to the
            // wire envelope — see #153. The redacted public message
            // carries only the firing guardrail's name (#519 B.4b) so
            // callers can't enumerate the blocklist by inspecting
            // error responses.
            // AIBP-Cloud#1013: the blocked request's body is captured
            // into full-content exporters, so run the mask-action rewrite
            // BEFORE returning — otherwise the capture would export the
            // pre-mask text the success path would have masked. (Remote
            // segment masks — moderate_body's Bedrock pass — are still
            // skipped: the request is dead, don't burn a provider call;
            // those entities were never locally detected.)
            crate::redact::merge_counts(
                redactions_out,
                crate::redact::redact_chat_format(resolved_chain.as_ref(), req),
            );
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %req.model,
                reason = %reason,
                "guardrail blocked request"
            );
            return Err(with_model(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            )));
        }
        GuardrailVerdict::Bypass { reason } => {
            bypass_reason = Some(reason);
        }
    }

    // #932: mask-action PII rules rewrite the request in place AFTER the
    // block check passes and BEFORE any downstream use — the semantic-
    // routing embedding, the cache-key fingerprint, and the upstream
    // dispatch all see the masked text, so the matched values never leave
    // the gateway.
    crate::redact::merge_counts(
        redactions_out,
        crate::redact::redact_chat_format(resolved_chain.as_ref(), req),
    );

    // Key-level budgets, decided from the pushed budget documents.
    crate::budget::enforce_key(state, snapshot, auth).map_err(&with_model)?;

    // Resolve the attempt-list of underlying Model entries. A semantic
    // router embeds the request and scores it against route examples to
    // pick its single target; a routing group walks targets per strategy;
    // a direct model dispatches to itself. Either way the dispatch loop
    // below drives the resulting attempt list, so semantic routing reuses
    // the full streaming / failover / telemetry machinery and only adds
    // the "which target + which route" decision. `semantic_route` carries
    // the matched route name (None on a fall-through to `default` or a
    // non-semantic request) for the `x-aibp-route` response header.
    let (attempt_models, semantic_route): (Vec<AttemptModel>, Option<String>) =
        if virtual_entry.value.is_semantic() {
            let prompt = last_user_message_text(req).unwrap_or_default();
            crate::semantic::resolve(
                state,
                snapshot,
                &virtual_entry,
                &prompt,
                &client.source_ip,
                request_id,
            )
            .await
            .map_err(&with_model)?
        } else {
            let budget_gate = crate::budget::gate(state, snapshot);
            let attempts = resolve_attempt_models(
                &state.routing,
                &state.runtime_status,
                &state.pricing,
                snapshot,
                &req.model,
                &virtual_entry.id,
                &virtual_entry.value,
                RoutingRequest {
                    tags: &client.routing_tags,
                    headers: Some(&client.headers),
                    api_key_id: auth.entry.id.as_str(),
                    source_ip: &client.source_ip,
                    context_origin: None,
                    budget: Some(&budget_gate),
                },
            )
            .map_err(&with_model)?;
            (attempts, None)
        };

    // For non-routing requests, surface a misconfigured bridge as a
    // proper 503 rather than burying it inside a generic Bridge error.
    // Routing requests rely on the loop's `is_retryable` path so a
    // single bad provider doesn't take down the whole request.
    //
    // Skip an ensemble entry: it intentionally carries no
    // provider/provider_key_id (those live on its panel/judge members),
    // so `require_provider` would 400 here. Its members are resolved
    // and dispatched in `dispatch_ensemble`, branched below.
    if attempt_models.len() == 1 && !virtual_entry.value.is_ensemble() {
        let only = &attempt_models[0].model;
        let _provider = crate::dispatch::require_provider(only).map_err(with_model)?;
        // Pre-flight the PK-based two-tier dispatch so a missing
        // family/specialized bridge surfaces as 503 here, before
        // we commit to a long upstream call.
        let pk_entry = crate::dispatch::resolve_provider_key(snapshot, only).map_err(with_model)?;
        if crate::dispatch::resolve_bridge(&state.hub, &pk_entry.value).is_none() {
            return Err(with_model(ProxyError::ProviderUnavailable));
        }
    }

    // Multi-layer rate-limit reservation (api_key inline + model inline + policies).
    // `mut` so a routing dispatch can fold the winning target's model-layer
    // reservation into it once the winner is known (AIBP-Cloud#1087).
    let model_rl = crate::quota::ModelRateLimit::from_model(
        &req.model,
        &virtual_entry.id,
        &virtual_entry.value,
    );
    let mut reservation = crate::quota::enforce_rate_limit(state, snapshot, auth, Some(&model_rl))
        .await
        .map_err(&with_model)?;

    let now = created_ts();

    // Ensemble path: fan the request out to the panel + judge instead of
    // dispatching a single upstream. Branches here — after the single
    // entry-level rate-limit reservation, before the streaming/failover
    // machinery — because an ensemble entry has no provider/provider_key_id
    // and no `routing.targets`, so the attempt loop below does not apply to
    // it. `dispatch_ensemble` owns the fan-out, judge synthesis, output
    // guardrail, token commit, and per-sub-call telemetry.
    if virtual_entry.value.is_ensemble() {
        return dispatch_ensemble(
            state,
            auth,
            snapshot,
            &virtual_entry,
            req,
            request_id,
            now,
            reservation,
            &resolved_chain,
            &applied_guardrails,
            audit_out,
            bypass_reason,
            &model_id,
            &auth.entry.id,
            client,
            redactions_out.clone(),
            monitor_hits_out.clone(),
        )
        .await;
    }

    // Streaming path (#554): walk the target list with first-chunk
    // fallback. For each target we connect, then peek the first stream
    // chunk under the per-chunk read timeout (`stream_timeout`, falling
    // back to `timeout`). A first-chunk failure — connect error, an error
    // chunk, an empty stream, or a read timeout — fails over to the next
    // target before any bytes reach the client, exactly like the
    // non-streaming loop. The peeked chunk is re-prepended so the SSE pump
    // sees the full stream; the wrapper keeps enforcing the read timeout on
    // the remaining chunks, so a mid-stream stall terminates the response
    // (no fallback once the 200 is committed).
    if req.is_streaming() {
        let retry_on_429 = virtual_entry
            .value
            .routing
            .as_ref()
            .map(|r| r.retry_on_429_or_default())
            .unwrap_or(false);
        let fallback_statuses: &[u16] = virtual_entry
            .value
            .routing
            .as_ref()
            .map(|r| r.fallback_on_statuses_or_default())
            .unwrap_or(&[]);
        let is_routing_request =
            virtual_entry.value.routing.is_some() || virtual_entry.value.is_semantic();
        let mut stream_routing = RoutingTelemetry::for_request(&virtual_entry.value.display_name)
            .with_trace(client.trace.clone());
        let mut last_err: Option<BridgeError> = None;
        // The un-flattened per-target quota rejection, kept only while it
        // is the loop's LATEST failure: on exhaustion it is surfaced
        // instead of its flattened BridgeError twin so the 429 keeps the
        // structured `error.policy` attribution (AIBP-Cloud#892).
        let mut last_reserve_reject: Option<ProxyError> = None;

        struct StreamWin {
            model: aibp_core::Model,
            /// Snapshot id of the winning target — the emitted event's
            /// `model_id` (AIBP-Cloud#790). Equals the requested
            /// entry's id for direct (non-routing) requests.
            target_id: String,
            provider_lc: String,
            pk_id: String,
            upstream: aibp_gateway::ChatChunkStream,
            idx: u32,
            kind: &'static str,
            /// When this attempt began. The end-of-stream UsageEvent
            /// reports `attempt_started.elapsed()` so `latency_ms` covers
            /// this attempt alone, matching the failed-attempt events and
            /// the non-streaming winner (#655 contract in `usage.rs`).
            attempt_started: Instant,
        }
        let mut won: Option<StreamWin> = None;
