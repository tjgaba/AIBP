//! `POST /v1/audio/{transcriptions,translations,speech}` — audio API
//! pass-through.
//!
//! Three sub-endpoints with different request shapes:
//!
//! * **transcriptions** & **translations** — `multipart/form-data` with an
//!   audio `file`, a `model` field, and optional metadata fields.
//!   The gateway resolves the model name, swaps in the upstream model id,
//!   and re-assembles the multipart form before forwarding.
//!
//! * **speech** — JSON body `{model, input, voice, …}`.
//!   Standard JSON passthrough, identical to `/v1/completions`.
//!
//! In all cases the upstream response is returned verbatim: JSON for
//! transcription/translation results, binary audio bytes for speech.
//!
//! Auth and model authorisation follow the same rules as every other
//! proxy endpoint.

use aibp_core::AppliedGuardrail;
use aibp_gateway::{ChatMessage, ChatResponse, FinishReason, UsageStats};
use aibp_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::body::Bytes;
use axum::extract::{Multipart, State};
use axum::http::{header, HeaderMap};
use axum::response::{IntoResponse, Response};
use axum::Json;
use reqwest::multipart;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Per-request payload from a successful multipart dispatch
/// (transcriptions/translations) — adds `model_id` + parsed `usage` to
/// the response/model/provider triplet so the handler can emit a
/// UsageEvent (#406).
struct AudioDispatchSuccess {
    response: Response,
    model_name: String,
    provider: String,
    model_id: String,
    /// Resolved ProviderKey UUID — feeds the per-PK telemetry attribution
    /// tags on the emitted UsageEvent (AIBP-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AIBP-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// The upstream `usage` token block when the model returns one
    /// (gpt-4o-transcribe). `None` for whisper-1 (no usage block) — those
    /// still emit a zero-token event so the request is visible +
    /// attributed.
    usage: Option<UsageStats>,
    /// Set on the streamed-transcription relay (#998): the SSE frames are
    /// consumed by the caller after this handler returns, so the terminal
    /// event's counts are only known inside the stream — its Drop guard
    /// owns the UsageEvent and `usage` stays `None` here. Guards the
    /// handler against a second, zero-token emit.
    usage_handled_by_stream: bool,
    /// Audio length in seconds — the cost basis for the duration-billed
    /// models (whisper-1), which report no tokens at all (#457).
    duration_seconds: f64,
    /// The `{kind, hook}` set of guardrails that governed this request
    /// (#379 parity, wired with #696) — surfaced on the emitted UsageEvent.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Per-detector PII mask counts (#932/#696): the multipart `prompt`
    /// field (input side) + the transcript (output side), merged. Attached
    /// to the emitted UsageEvent. Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AIBP-Cloud#562), input +
    /// output merged.
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    /// #696: set when an OUTPUT guardrail blocked the transcript AFTER the
    /// upstream billed for it. The response body is the redacted 422, but
    /// `usage` keeps the billed counts so the UsageEvent (marked
    /// `guardrail_blocked`) doesn't under-report spend — same convention as
    /// completions #911 [23] / responses #543.
    guardrail_blocked: bool,
    /// The refusal's own text, from [`crate::attempt::gateway_error_message`],
    /// so the usage event names the block the way an input refusal does.
    /// Empty when nothing was blocked.
    guardrail_block_message: String,
    /// Captured request/response content for content-capturing exporters
    /// (#700, LiteLLM parity: the audio bytes are represented by their
    /// sha256, text form fields verbatim; the response is the post-redaction
    /// transcript). `Some` only when an exporter opted into
    /// `content_mode = full`.
    captured_content: Option<CapturedContent>,
}

// ─────────────────────────────────────────────────────────────────────────────
// /v1/audio/transcriptions
// ─────────────────────────────────────────────────────────────────────────────

pub async fn transcriptions(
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
                "/v1/audio/transcriptions",
                &request_id,
                Some(&api_key_id),
                started,
                crate::reject::Envelope::OpenAi,
                ProxyError::InvalidRequest("invalid multipart form data".into()),
            );
        }
    };

    // Loaded by `multipart_dispatch` AFTER the upload is drained, then
    // reused by the emits below (#941) — see the note on its signature.
    let mut snapshot = None;

    // See `embeddings`: filled inside `multipart_dispatch` so the failure
    // branch — where a guardrail block lands — stamps the enforced hits
    // too (AIBP-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();

    match multipart_dispatch(
        &state,
        &mut snapshot,
        &auth,
        multipart,
        // Version-independent path — multipart_dispatch's URL builder
        // appends it to the configured api_base.
        "/audio/transcriptions",
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            // `multipart_dispatch` loaded it once the upload was drained.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let elapsed = started.elapsed();
            // Actual status, not a hardcoded 200 — the #696 billed-then-
            // output-blocked path returns Ok(success) carrying a 422.
            let status = success.response.status().as_u16();
            // ONE ProviderKey lookup for both terminal emits (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            let deferred_metrics = record_audio_metrics(
                &state,
                &pk,
                "/v1/audio/transcriptions",
                &auth,
                &success,
                status,
                elapsed,
                routing.fallback_count() > 0,
                success.usage_handled_by_stream.then_some(started),
            );
            // On this family the flag IS "the response is a live relay" — it
            // is set only inside the `is_event_stream` branch and is what
            // labels the metric as streaming — so there is no second
            // predicate to conjoin, unlike `/v1/messages` and
            // `/v1/responses`. If it ever comes to mean "already emitted"
            // too, park on the relay itself instead: a parked line with no
            // later emitter is a line silently lost.
            if let Some(deferred_metrics) = deferred_metrics {
                // A relayed transcription stream has no outcome yet — the caller may
                // read it to the terminal event or walk away. Park the line and
                // let the relay's own Drop emitter write it beside the usage
                // event it already owns (AIBP-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/audio/transcriptions",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &success.model_name)
                    .with_routing(&routing),
                    deferred_metrics,
                );
            } else {
                emit_access_log(
                    "POST",
                    "/v1/audio/transcriptions",
                    &success.model_name,
                    &success.provider,
                    &api_key_id,
                    status,
                    elapsed,
                    &request_id,
                    &routing,
                    None,
                );
            }
            // One zero-token event per attempt that failed before the
            // winner (#655); a live relay's own event is the winner's.
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSCRIPTION,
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
            // #998: the streamed relay's Drop guard emits the event once
            // the terminal `transcript.text.done` has been parsed off the
            // wire; emitting here too would double-count the request with
            // zero tokens.
            if !success.usage_handled_by_stream {
                emit_audio_usage(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    "/v1/audio/transcriptions",
                    crate::operation::TRANSCRIPTION,
                    &success,
                    &api_key_id,
                    status,
                    elapsed,
                    &client,
                    &audit,
                    routing.winner(),
                );
            }
            success.response
        }
        Err(err) => {
            // The dispatch can fail before it ever loaded one (a malformed
            // form), so fall back rather than assume.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                "POST",
                "/v1/audio/transcriptions",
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
            // AIBP-Cloud#1325: the multipart form is parsed inside the
            // dispatch that failed, so this branch never sees the model —
            // but the request's attribution cell recorded it along with the
            // target it selected, so an upstream failure here is attributed
            // exactly like on the JSON endpoints instead of landing wholly
            // on `unknown`.
            let metric_model =
                crate::request_metrics::LastTarget::requested_model(&snapshot, &attributed);
            crate::request_metrics::record(
                &state,
                "/v1/audio/transcriptions",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs. The model
            // isn't extracted from the multipart form on this error path, so
            // requested_model is empty; status + error class still identify it.
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSCRIPTION,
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
                    crate::operation::TRANSCRIPTION,
                    "openai",
                    &request_id,
                    "",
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

// ─────────────────────────────────────────────────────────────────────────────
// /v1/audio/translations
// ─────────────────────────────────────────────────────────────────────────────

pub async fn translations(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();

    // See `transcriptions`: the rejection is recorded, not silently bare.
    let multipart = match multipart {
        Ok(multipart) => multipart,
        Err(_) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/audio/translations",
                &request_id,
                Some(&api_key_id),
                started,
                crate::reject::Envelope::OpenAi,
                ProxyError::InvalidRequest("invalid multipart form data".into()),
            );
        }
    };

    // Loaded by `multipart_dispatch` AFTER the upload is drained, then
    // reused by the emits below (#941) — see the note on its signature.
    let mut snapshot = None;

    // See `embeddings`: filled inside `multipart_dispatch` so the failure
    // branch — where a guardrail block lands — stamps the enforced hits
    // too (AIBP-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();

    match multipart_dispatch(
        &state,
        &mut snapshot,
        &auth,
        multipart,
        // Version-independent path — multipart_dispatch's URL builder
        // appends it to the configured api_base.
        "/audio/translations",
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            // `multipart_dispatch` loaded it once the upload was drained.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let elapsed = started.elapsed();
            // Actual status, not a hardcoded 200 — the #696 billed-then-
            // output-blocked path returns Ok(success) carrying a 422.
            let status = success.response.status().as_u16();
            // ONE ProviderKey lookup for both terminal emits (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            let deferred_metrics = record_audio_metrics(
                &state,
                &pk,
                "/v1/audio/translations",
                &auth,
                &success,
                status,
                elapsed,
                routing.fallback_count() > 0,
                success.usage_handled_by_stream.then_some(started),
            );
            if let Some(deferred_metrics) = deferred_metrics {
                // A relayed transcription stream has no outcome yet — the caller may
                // read it to the terminal event or walk away. Park the line and
                // let the relay's own Drop emitter write it beside the usage
                // event it already owns (AIBP-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/audio/translations",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &success.model_name)
                    .with_routing(&routing),
                    deferred_metrics,
                );
            } else {
                emit_access_log(
                    "POST",
                    "/v1/audio/translations",
                    &success.model_name,
                    &success.provider,
                    &api_key_id,
                    status,
                    elapsed,
                    &request_id,
                    &routing,
                    None,
                );
            }
            // One zero-token event per attempt that failed before the
            // winner (#655); a live relay's own event is the winner's.
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSLATION,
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
            // #998: the streamed relay's Drop guard emits the event once
            // the terminal `transcript.text.done` has been parsed off the
            // wire; emitting here too would double-count the request with
            // zero tokens.
            if !success.usage_handled_by_stream {
                emit_audio_usage(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    "/v1/audio/translations",
                    crate::operation::TRANSLATION,
                    &success,
                    &api_key_id,
                    status,
                    elapsed,
                    &client,
                    &audit,
                    routing.winner(),
                );
            }
            success.response
        }
        Err(err) => {
            // The dispatch can fail before it ever loaded one (a malformed
            // form), so fall back rather than assume.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                "POST",
                "/v1/audio/translations",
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
            // AIBP-Cloud#1325: the multipart form is parsed inside the
            // dispatch that failed, so this branch never sees the model —
            // but the request's attribution cell recorded it along with the
            // target it selected, so an upstream failure here is attributed
            // exactly like on the JSON endpoints instead of landing wholly
            // on `unknown`.
            let metric_model =
                crate::request_metrics::LastTarget::requested_model(&snapshot, &attributed);
            crate::request_metrics::record(
                &state,
                "/v1/audio/translations",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs (model not
            // extracted on the multipart error path → empty requested_model).
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSLATION,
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
                    crate::operation::TRANSLATION,
                    "openai",
                    &request_id,
                    "",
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

// ─────────────────────────────────────────────────────────────────────────────
// /v1/audio/speech
// ─────────────────────────────────────────────────────────────────────────────

pub async fn speech(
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
                "/v1/audio/speech",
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

    // See `embeddings`: filled inside `speech_dispatch` so the failure
    // branch — where a guardrail block lands — stamps the enforced hits
    // too (AIBP-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match speech_dispatch(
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
            // One ProviderKey lookup for the metric emit + the usage event
            // below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            // The audio has not streamed yet — the caller may read it to the
            // end or walk away, and the upstream may fail part-way. Park the
            // line for the relay's own emitter to write beside the usage
            // event (AIBP-Cloud#1571), as the transcription stream does.
            crate::attribution::defer_access_log(
                crate::attribution::PendingAccessLog::new(
                    "POST",
                    "/v1/audio/speech",
                    &request_id,
                    &api_key_id,
                    started,
                )
                .with_model(&success.provider, &model_name)
                .with_routing(&routing),
                crate::request_metrics::PendingRequestMetrics::at_stream_end(
                    &state,
                    "/v1/audio/speech",
                    crate::request_metrics::Caller::new(&auth),
                    crate::request_metrics::Upstream {
                        provider: &success.provider,
                        model: &model_name,
                        upstream_model: &success.upstream_model,
                        pk: pk.labels(),
                        is_fallback: routing.fallback_count() > 0,
                        ..Default::default()
                    },
                    started,
                ),
            );
            // One zero-token event per attempt that failed before the
            // winner (#655); the relay's own event is the winner's.
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::SPEECH,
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
            // Issue #406: /v1/audio/speech (TTS) returns binary audio
            // with no usage block — emit a zero-token UsageEvent so the
            // request is visible in /logs and attributed to the api_key.
            // (TTS is billed per input character; that cost basis is the
            // same cross-repo follow-up as audio duration.) Emitted when
            // the audio ends, so it records how it ended: a caller that
            // left is a 499, an upstream failure its own status.
            let SpeechDispatchSuccess {
                mut response,
                body,
                read_timeout,
                provider,
                model_id,
                provider_key_id,
                upstream_model,
                applied_guardrails,
                redactions,
                monitor_hits,
                captured_content,
                attempt_started,
            } = success;
            // The winner's event measures its own attempt, to the end of
            // the audio — not the attempts that failed before it.
            let winner = routing.winner().cloned();
            let state_c = state.clone();
            let client_c = client.clone();
            let request_id_c = request_id.clone();
            let api_key_id_c = api_key_id.clone();
            let model_name_c = model_name.clone();
            let expected_len = response
                .headers()
                .get(header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok());
            let relayed = speech_relay(body, read_timeout, expected_len, move |outcome| {
                // A stream can outlive several config generations, so the
                // emit reads a FRESH snapshot (#941).
                let snap = state_c.snapshot.load();
                let pk = crate::usage_attr::ResolvedPk::resolve(&snap, &provider_key_id);
                let winner = winner.map(|mut w| {
                    w.latency_ms = crate::attempt::ms_since(attempt_started);
                    w
                });
                emit_usage_event(
                    &state_c,
                    &snap,
                    &pk,
                    &request_id_c,
                    &model_id,
                    &model_name_c,
                    &api_key_id_c,
                    "/v1/audio/speech",
                    crate::operation::SPEECH,
                    &provider,
                    &upstream_model,
                    &applied_guardrails,
                    crate::attempt::stream_status(outcome.reached_end, outcome.failure.as_ref()),
                    started.elapsed(),
                    &UsageStats::default(),
                    // TTS is billed per input character, not by the length
                    // of the audio it produced — no duration cost basis here.
                    0.0,
                    &client_c,
                    redactions,
                    monitor_hits,
                    /* guardrail_blocked */ false,
                    captured_content.as_ref(),
                    &audit,
                    outcome.failure.as_ref(),
                    winner.as_ref(),
                );
            });
            *response.body_mut() = axum::body::Body::from_stream(relayed);
            response
        }
        Err(err) => {
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                "POST",
                "/v1/audio/speech",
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
                "/v1/audio/speech",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs with a
            // zero-token event (status + error class).
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::SPEECH,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
