//! `POST /v1/images/edits` — multipart image editing (AIBP-Cloud#1360).
//!
//! The editing models (`gpt-image-1`/`gpt-image-2`) take the source
//! image(s), an optional mask, the prompt and every tuning parameter in
//! one `multipart/form-data` body, so this route follows the audio
//! transcription shape — drain the form, resolve `model`, swap in the
//! upstream model id, rebuild the form and forward it — not the JSON
//! bridge dispatch `/v1/images/generations` uses.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor — 401 if auth fails.
//! 2. Drain every multipart field into memory (the snapshot is loaded
//!    only afterwards — #941 audit M2: a multi-second upload must not
//!    pin config resolved before it began).
//! 3. Resolve `model` → Model row → 404; `allowed_models` → 403;
//!    client-IP allowlist → 403.
//! 4. Input guardrails scan every `prompt` field (#545 parity with
//!    generations; the image bytes are not scannable text). Mask-action
//!    PII rules rewrite the prompt fields in place (#932/#696).
//! 5. Key-level + model-level rate limits reserve capacity (#542: after
//!    the guardrail check so a content block doesn't burn an RPM slot).
//! 6. Only the `openai` provider is dispatched — the documented
//!    `/v1/images/edits` route + form shape is OpenAI's (#168 parallel);
//!    anything else is rejected 400 at the gateway boundary.
//! 7. The form is rebuilt verbatim minus the `model` swap — unknown
//!    fields (`n`, `size`, `quality`, `background`, `input_fidelity`,
//!    repeated `image[]` parts, `mask`) forward untouched, so new
//!    upstream parameters need no gateway release.
//! 8. The JSON response relays back; the `usage` token block
//!    (gpt-image-*) feeds the UsageEvent + TPM/TPD commit exactly like
//!    generations (#911 [21]).
//!
//! `stream=true` (partial-image SSE) is rejected 400 for now: buffering
//! a stream the caller asked to watch grow is silent degradation, and
//! the live-relay plumbing (#998) is a follow-up, not a Phase 1 rider.

use aibp_core::AppliedGuardrail;
use aibp_gateway::ChatMessage;
use aibp_obs::{content_capture_cap, CapturedContent};
use axum::body::Bytes;
use axum::extract::{Multipart, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::Json;
use reqwest::multipart;
use serde_json::Value;
use std::time::Instant;

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;

const ENDPOINT: &str = "/v1/images/edits";

/// Per-request payload from a successful dispatch — the same shape the
/// generations handler consumes, minus `upstream_called` (this route has
/// no 501 half-success: every `Ok` came back from the upstream).
struct EditsDispatchSuccess {
    response: Response,
    model_name: String,
    provider: String,
    model_id: String,
    provider_key_id: String,
    upstream_model: String,
    applied_guardrails: Vec<AppliedGuardrail>,
    /// The upstream `usage` block (gpt-image-*). `None` still emits a
    /// zero-token event so the request is visible + attributed.
    usage: Option<aibp_gateway::UsageStats>,
    redactions: crate::redact::RedactionCounts,
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    captured_content: Option<CapturedContent>,
}

pub async fn image_edits(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();

    // Same silent class as the body-extractor rejections #863 collected: a
    // non-multipart content-type answered axum's bare 400 with no access
    // log, metrics, or envelope.
    let multipart = match multipart {
        Ok(multipart) => multipart,
        Err(_) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                ENDPOINT,
                &request_id,
                Some(&api_key_id),
                started,
                crate::reject::Envelope::OpenAi,
                ProxyError::InvalidRequest("invalid multipart form data".into()),
            );
        }
    };

    // Loaded by `dispatch` AFTER the upload is drained, then reused by
    // the emits below (#941) — see the note on audio's multipart_dispatch.
    let mut snapshot = None;

    // See `embeddings`: filled inside `dispatch` so the failure branch —
    // where a guardrail block lands — stamps the enforced hits too
    // (AIBP-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();

    match dispatch(
        &state,
        &mut snapshot,
        &auth,
        multipart,
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            crate::images::emit_access_log(
                ENDPOINT,
                &success.model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                None,
            );
            // One ProviderKey lookup for both terminal emits (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                ENDPOINT,
                crate::request_metrics::Caller::new(&auth),
                crate::request_metrics::Upstream {
                    provider: &success.provider,
                    model: &success.model_name,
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
                crate::operation::IMAGE_EDIT,
                &request_id,
                &success.model_name,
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
            crate::images::emit_usage_event(
                &state,
                &snapshot,
                &pk,
                ENDPOINT,
                crate::operation::IMAGE_EDIT,
                &request_id,
                &success.model_id,
                &success.model_name,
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
                true,
                routing.winner(),
            );
            success.response
        }
        Err(err) => {
            // The dispatch can fail before it ever loaded one (a
            // malformed form), so fall back rather than assume.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            crate::images::emit_access_log(
                ENDPOINT,
                Some(attributed.requested_model.as_str())
                    .filter(|m| !m.is_empty())
                    .unwrap_or("unknown"),
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                Some(&err),
            );
            // AIBP-Cloud#1325: the form is parsed inside the dispatch that
            // failed, so this branch never sees the model — the request's
            // attribution cell recorded the target it selected.
            let metric_model =
                crate::request_metrics::LastTarget::requested_model(&snapshot, &attributed);
            crate::request_metrics::record(
                &state,
                ENDPOINT,
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs. The
            // attribution cell carries the requested model for every
            // failure past model resolution (a guardrail 422, a provider
            // 400); earlier failures leave it empty — status + error
            // class still identify those.
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::IMAGE_EDIT,
                &request_id,
                &attributed.requested_model,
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
                    crate::operation::IMAGE_EDIT,
                    "openai",
                    &request_id,
                    &attributed.requested_model,
                    &api_key_id,
                    status,
