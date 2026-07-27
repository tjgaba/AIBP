//! `POST /v1/messages/count_tokens` — Anthropic token-counting passthrough.
//!
//! The Anthropic SDK exposes this as `anthropic.messages.countTokens(...)`,
//! the documented endpoint customers use to size a prompt (messages +
//! system + tools + images) before issuing a paid `/v1/messages` call.
//! Claude Code and most Anthropic-SDK apps call it, so a gateway that
//! omits the route forces callers to over-provision or bypass it (#418).
//!
//! This is the sibling sub-route of `/v1/messages`: same model-alias
//! resolution, same `x-api-key` + `anthropic-version` auth shape, same
//! Anthropic-shape error envelope (#336). The only differences from the
//! `/v1/messages` Anthropic passthrough are the upstream suffix
//! (`/messages/count_tokens`), the absence of streaming, and the tiny
//! `{"input_tokens": <int>}` response, which is forwarded verbatim.
//!
//! Guardrails: the **input** hook runs here, exactly as on `/v1/messages`;
//! the **output** hook does not (#555, revising #545).
//!
//! The two halves are asymmetric because the endpoint is. The response is
//! `{"input_tokens": <int>}` — the provider generated nothing, so an output
//! guardrail has no content to moderate and running one would be theatre.
//! The REQUEST is a different matter: this route ships the caller's entire
//! `system` + `messages` + `tools` payload to the provider, which is
//! precisely the transmission a PII / DLP / data-exfiltration guardrail
//! exists to govern. The original exemption argued the same payload gets
//! scanned when the caller issues the real `/v1/messages` call — but nothing
//! obliges a caller to ever issue it. `count_tokens` on its own is a
//! complete egress channel, and an operator's input policy was silently not
//! applied to it.
//!
//! Mask-action rules rewrite the body here too, before it is forwarded. That
//! also keeps the answer honest: `/v1/messages` masks the same spans, so the
//! count now describes the body the gateway would really send.
//!
//! Telemetry: this route is NOT metered and still emits a terminal
//! `UsageEvent` on every outcome, with `prompt_tokens`/`completion_tokens`
//! at zero. Those are two different questions, and the route answered only
//! the first: it generates nothing, so there is nothing to bill — but it
//! does forward the caller's whole payload to a real upstream, so every
//! question Logs exists to answer (did this request happen, which key sent
//! it, how long did it take, did a guardrail refuse it) had no row to read.
//! A refusal was the sharp end: `/v1/messages/count_tokens` can be blocked
//! by an input guardrail, and a refusal that emits no event is a 422 the
//! caller definitely saw and the "Guardrail blocks" view cannot find
//! (AIBP-Cloud#1435, the same failure mode as AIBP-Cloud#1428).
//! `guardrail_coverage`'s census asserts the reporting half over the
//! surfaces it reads out of the router, so this cannot regress quietly.
//!
//! Scope: Anthropic-backed models only. `count_tokens` has no upstream
//! equivalent for OpenAI/Gemini/DeepSeek, so a non-Anthropic Model is
//! rejected with a 400 at the gateway boundary (parallel to `/v1/rerank`
//! §168 / `/v1/responses` §4.6) rather than dispatched to an upstream
//! that would 404 — and rather than the gateway emitting a misleading
//! 404 of its own, which was the bug this route closes.
//!
//! Reference:
//! - Anthropic Count Message Tokens API:
//!   <https://platform.claude.com/docs/en/api/messages-count-tokens>
//!   (`POST /v1/messages/count_tokens` → `{"input_tokens": <int>}`).
//! - Other OpenAI-compatible gateways expose the same route as a
//!   user-facing passthrough and hit the identical "route missing from
//!   the list" bug.

use aibp_obs::AccessLog;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue};
use axum::response::Response;
use axum::Json;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::messages::ANTHROPIC_VERSION;
use crate::state::ProxyState;

pub async fn count_tokens(
    State(state): State<ProxyState>,
    auth: Result<AuthenticatedKey, ProxyError>,
    client: ClientContext,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    // Auth / body-extractor rejections must render the Anthropic-shape
    // envelope so the Claude SDK's parser recognises them (#336) — same
    // policy as /v1/messages. The shared helper keeps the body-rejection
    // discrimination (malformed JSON vs 413 cap vs transport error) in
    // lockstep with the sibling route.
    let auth = match auth {
        Ok(a) => a,
        Err(e) => return e.into_anthropic_response(),
    };
    let started = Instant::now();
    let Json(mut body) = match body {
        Ok(j) => j,
        // Answer through `reject` — see messages.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/messages/count_tokens",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::Anthropic,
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

    // Filled inside `dispatch`, so the failure branch — where a guardrail
    // block lands — stamps the enforced hits too (AIBP-Cloud#1330 / #1024).
    let mut screening = InputScreening::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        &state,
        &snapshot,
        &auth,
        &mut body,
        &request_id,
        &client,
        &mut screening,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            // One ProviderKey lookup per completion (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                "/v1/messages/count_tokens",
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
            // One zero-token event per attempt that failed first (#655);
            // the winner's is the terminal one below.
            crate::usage_attr::emit_failed_attempts_as(
                &state,
                &snapshot,
                crate::operation::COUNT_TOKENS,
                "anthropic",
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &screening.applied,
                &routing.attempts,
                false,
                false,
                Vec::new(),
                crate::redact::RedactionCounts::new(),
                &screening.audit,
            );
            emit_usage_event(
                &state,
                &snapshot,
                &pk,
                &request_id,
                &success.model_id,
                &model_name,
                &api_key_id,
                status,
                success.upstream_elapsed,
                elapsed,
                &client,
                &screening,
                routing.winner(),
            );
            // After the event: the count's id comes off the provider's
            // response head, which the event took.
            let provider_request_id = crate::attribution::terminal_provider_request_id();
            emit_access_log(
                &model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                Some(&provider_request_id),
                None,
                &routing,
            );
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
                Some(&err),
                &routing,
            );
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // AIBP-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/messages/count_tokens",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                elapsed,
            );
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts_as(
                &state,
                &snapshot,
                crate::operation::COUNT_TOKENS,
                "anthropic",
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &screening.applied,
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                screening.monitor_hits.clone(),
                screening.redactions.clone(),
                &screening.audit,
            );
            // A failed count_tokens is a request the operator has to be
            // able to find, and a guardrail refusal is the one that must
            // carry the flag the "Guardrail blocks" view filters on. A
            // failure no attempt answers for — pre-dispatch — is this one
            // zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::COUNT_TOKENS,
                    "anthropic",
                    &request_id,
                    &model_name,
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&screening.audit),
                    crate::usage_attr::enforced_hits(&screening.audit),
                    crate::usage_attr::guardrail_scores(&screening.audit),
                    crate::usage_attr::bypass_reason(&screening.audit),
                );
            }
            // Anthropic-shape envelope (#336) — count_tokens callers are
            // the Anthropic SDK, not OpenAI-compatible clients.
            err.into_anthropic_response()
        }
    }
}

/// What the input hook produced, for the terminal `UsageEvent` to carry.
///
/// An out-param rather than part of [`CountTokensSuccess`] because the
/// failure branch needs it too — a guardrail refusal IS the error, so the
/// error event is the one that must not drop the audit.
#[derive(Default)]
struct InputScreening {
    /// The request's ENFORCE-mode audit handle (AIBP-Cloud#1330).
    audit: crate::usage_attr::GuardrailAudit,
    /// The `{kind, hook}` set of guardrails that governed the request
    /// (#379 parity) — surfaced on the event so Logs can show them.
    applied: Vec<aibp_core::AppliedGuardrail>,
    /// Monitor-mode observations (AIBP-Cloud#562).
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    /// Per-detector PII mask counts (#932/#696). Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
}

/// Run the resolved input guardrail chain over the Anthropic-shaped body,
/// blocking before dispatch and writing mask-action rewrites back into
/// `body` (which is what `count_tokens_to_target` forwards upstream).
///
/// Deliberately mirrors `messages::dispatch_inner`'s block rather than
/// sharing a helper with it: that one threads the same telemetry through a
/// retrying per-attempt emitter, and this route has a single terminal
/// event. Keeping the shapes parallel is what the `guardrail_coverage`
/// census asserts.
async fn screen_input(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    model_entry_id: &str,
    model_name: &str,
    body: &mut Value,
    screening: &mut InputScreening,
) -> Result<(), ProxyError> {
    let chain = state
        .guardrail_index
        .resolve(&aibp_guardrails::RequestContext {
            passthrough_route_id: "",
            model_id: model_entry_id,
            mcp_server_id: "",
            api_key_id: &auth.entry.id,
            team_id: auth.key().team_id.as_deref(),
        });
    screening.applied = chain.applied().to_vec();
    screening.audit = chain.audit_log();
    if chain.is_empty() {
        return Ok(());
    }
    // Fail closed on a body the scanner cannot read — see the same arm in
    // `messages.rs`. Only when some guardrail would both read the request
    // and refuse when it cannot evaluate it.
    let chat = match aibp_provider_anthropic::parse_inbound_request_for_scan(body) {
        Ok(chat) => chat,
        Err(err) => {
            if !aibp_guardrails::Guardrail::refuses_unevaluable_input(&chain) {
                tracing::debug!(
                    guardrail_hook = "input",
                    model = %model_name,
                    error = %err,
                    "cannot scan /v1/messages/count_tokens body for guardrails; \
                     nothing attached both reads the request and fails closed",
                );
                // See the same arm in `messages.rs`: unscreened is a
                // bypass, under the tag the fail-closed direction uses.
                chain.record_unevaluable_input_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                return Ok(());
            }
            tracing::warn!(
                guardrail_hook = "input",
                model = %model_name,
                error = %err,
                "cannot scan /v1/messages/count_tokens body for guardrails; blocking",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                None,
                Some(crate::error::TAG_UNSCANNABLE_BODY),
            ));
        }
    };
    let (verdict, monitor_hits) =
        aibp_guardrails::Guardrail::check_input_non_segment_observed(&chain, &chat).await;
    screening.monitor_hits = monitor_hits;
    // Same scan-only submission as `/v1/messages` — the two routes screen
    // the same body with the same chain and must reach the same verdict.
    let signed_reasoning = crate::redact::anthropic_signed_reasoning_texts(body);
    let verdict = crate::redact::moderate_body_scanning(
        &chain,
        crate::redact::Direction::Input,
        Some(chat.model.as_str()),
        verdict,
        &mut screening.redactions,
        // The segment pass's monitor-mode observations belong on the same
        // event as the non-segment ones above. A throwaway `Vec` here made
        // this route report fewer monitor hits than `/v1/messages` for an
        // identical body and chain — and the scan-only channel feeds this
        // pass more text, so the gap would have widened.
        &mut screening.monitor_hits,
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
        tracing::warn!(
            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
            guardrail_hook = "input",
            model = %model_name,
            reason = %reason,
            "guardrail blocked /v1/messages/count_tokens request",
        );
        return Err(crate::error::guardrail_block_error(
            "request",
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        ));
    }
    // Mask-action rules rewrite the body that is about to be forwarded.
    // Merged, not discarded: `/v1/messages` merges the same pass into the
    // counts its event reports (#932), and the two routes screen the same
    // body with the same chain — a mask this side under-reported would
