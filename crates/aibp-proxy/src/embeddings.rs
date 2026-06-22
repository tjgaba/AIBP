//! `POST /v1/embeddings` — OpenAI-compatible embeddings pass-through.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor — 401 if auth fails.
//! 2. Parse [`EmbeddingRequestBody`] from JSON.
//! 3. Resolve model name → `Model` in snapshot → 404 if absent.
//! 4. Check `allowed_models` → 403 if denied.
//! 5. Look up Bridge on Hub → 503 if not registered.
//! 6. Normalise `input` (single string → one-element vec).
//! 7. Call `bridge.embed(req, ctx)` → forward response as JSON.
//! 8. On completion: record metrics and emit access log.
//!
//! Errors follow the same OpenAI-style envelope as chat completions.
//! Providers that don't implement embeddings return a 501 with
//! `"type": "not_implemented"`.

use aibp_core::AppliedGuardrail;
use aibp_gateway::{BridgeCapability, BridgeError, ChatFormat, ChatMessage, EmbeddingRequest};
use aibp_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::{ErrorEnvelope, ProxyError};
use crate::state::ProxyState;

/// The request body accepted by `POST /v1/embeddings`.
///
/// `input` may be a single string **or** an array of strings; both are
/// handled by the `InputField` helper so callers don't need to know.
#[derive(Debug, Deserialize, serde::Serialize)]
pub struct EmbeddingRequestBody {
    pub model: String,
    pub input: InputField,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_types: Option<serde_json::Value>,
    /// Every other field the caller sent (`user`, …).
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// The client-facing request body as content capture records it: the text
/// `serde_json::to_string` of the [`EmbeddingRequestBody`] gave, written
/// from the shared request once the upstream has answered instead of
/// serialized up front and held across the upstream wait.
fn captured_embeddings_prompt(req: &EmbeddingRequest) -> String {
    #[derive(serde::Serialize)]
    #[serde(untagged)]
    enum Input<'a> {
        Single(&'a str),
        Multi(&'a [String]),
        Tokens(&'a serde_json::Value),
    }
    #[derive(serde::Serialize)]
    struct Body<'a> {
        model: &'a str,
        input: Input<'a>,
        encoding_format: &'a Option<String>,
        dimensions: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        input_type: &'a Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        embedding_types: &'a Option<serde_json::Value>,
        #[serde(flatten)]
        extra: &'a serde_json::Map<String, serde_json::Value>,
    }
    let input = match (&req.token_input, req.input.as_slice()) {
        (Some(tokens), _) => Input::Tokens(tokens),
        (None, [single]) if req.input_was_single => Input::Single(single),
        (None, all) => Input::Multi(all),
    };
    serde_json::to_string(&Body {
        model: &req.model,
        input,
        encoding_format: &req.encoding_format,
        dimensions: req.dimensions,
        input_type: &req.input_type,
        embedding_types: &req.embedding_types,
        extra: &req.extra,
    })
    .unwrap_or_default()
}

/// The token ids in a token-id `input`, nested arrays included.
fn token_id_count(tokens: &serde_json::Value) -> u32 {
    match tokens {
        serde_json::Value::Array(items) => items
            .iter()
            .fold(0u32, |acc, item| acc.saturating_add(token_id_count(item))),
        _ => 1,
    }
}

/// Deserialises every form of the OpenAI embeddings `input` field: a
/// string, an array of strings, an array of token ids, or an array of
/// token-id arrays.
#[derive(Debug, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum InputField {
    Single(String),
    Multi(Vec<String>),
    Tokens(Vec<u64>),
    TokenArrays(Vec<Vec<u64>>),
}

impl InputField {
    /// The text inputs; token ids have none.
    pub fn into_vec(self) -> Vec<String> {
        match self {
            InputField::Single(s) => vec![s],
            InputField::Multi(v) => v,
            InputField::Tokens(_) | InputField::TokenArrays(_) => Vec::new(),
        }
    }

    /// The token ids as the caller sent them, `None` for text input.
    fn token_input(&self) -> Option<serde_json::Value> {
        match self {
            InputField::Tokens(_) | InputField::TokenArrays(_) => serde_json::to_value(self).ok(),
            InputField::Single(_) | InputField::Multi(_) => None,
        }
    }
}

/// Build a [`ChatFormat`] of user messages from the embeddings `input` so
/// the input guardrail chain can scan it (#719). Each non-empty string
/// becomes one user message; the synthesized request is never sent
/// upstream (the original `input` shape is forwarded verbatim).
fn embeddings_input_to_chat(model: &str, input: &InputField) -> ChatFormat {
    let messages = match input {
        InputField::Single(s) if !s.is_empty() => vec![ChatMessage::user(s.clone())],
        InputField::Single(_) => Vec::new(),
        InputField::Multi(v) => v
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| ChatMessage::user(s.clone()))
            .collect(),
        // Token ids carry no text to scan.
        InputField::Tokens(_) | InputField::TokenArrays(_) => Vec::new(),
    };
    ChatFormat::new(model, messages)
}

pub async fn embeddings(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Issue #401 (follow-up to #324): catch the JSON-extractor
    // rejection here so we can map it to OpenAI's documented 400
    // invalid_request_error wire shape. Axum's `Json<T>` extractor
    // returns 422 on JsonDataError (valid-JSON-but-missing-required-
    // field, e.g. no `model` / no `input`), which diverges from
    // OpenAI — every SDK that branches on 400 vs 422 sees different
    // semantics here than it does talking to api.openai.com. Same
    // discriminate-then-map pattern chat.rs uses for #324.
    body: Result<Json<EmbeddingRequestBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();
    let body = match body {
        Ok(Json(b)) => b,
        // Classification stays in the shared helper so this route can't
        // drift from its siblings on the 413-vs-400 rules; `reject` gives
        // the refusal the same access log + metrics a served request gets.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/embeddings",
                &request_id,
                Some(&api_key_id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let model_name = body.model.clone();
    crate::span_facts::note_request(
        &client,
        Some(aibp_obs::GenAiRequestParams {
            encoding_formats: body.encoding_format.iter().cloned().collect(),
            embedding_dimensions: body.dimensions.map(i64::from),
            ..Default::default()
        }),
    );
    // One snapshot for the whole request (#941): dispatch, the terminal
    // metric emit and the usage event all read this handle instead of
    // loading their own. The request's view of config is therefore frozen
    // at entry — see the module note on `ProxyState::snapshot`.
    let snapshot = state.snapshot.load();

    // Cloned off the resolved chain inside `dispatch` so BOTH terminal
    // branches below can stamp the request's enforced guardrail hits — the
    // failure branch most of all, since a guardrail block arrives here as
    // an error (AIBP-Cloud#1330 / #1024).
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
                "/v1/embeddings",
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
                crate::operation::EMBEDDINGS,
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
            // Issue #226: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs analytics see embeddings
            // spend. Pre-#226 the embedding handler dropped the
            // event entirely, so any /v1/embeddings traffic was
            // invisible to budget enforcement and billing
            // reconciliation. The route's own 501, which made no upstream
            // call, records zero tokens.
            {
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
                    success.prompt_tokens,
                    success.usage_estimated,
                    success.upstream_total_tokens,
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
                "/v1/embeddings",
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
                crate::operation::EMBEDDINGS,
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
                    crate::operation::EMBEDDINGS,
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

/// Per-request payload from a successful dispatch — carries
/// everything the handler needs to emit access-log + UsageEvent +
/// the actual HTTP response. Pre-#226 the dispatch only returned
/// the response + provider label; expanding to a struct surfaces
/// the model_id + prompt_tokens the UsageEvent emission needs
/// without threading two more positional args through the handler.
struct EmbedDispatchSuccess {
    response: Response,
    provider: String,
    model_id: String,
    /// Resolved ProviderKey UUID — feeds the per-PK telemetry attribution
    /// tags on the emitted UsageEvent (AIBP-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AIBP-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// The `{kind, hook}` set of guardrails that governed this request (#379
    /// parity) — surfaced on the emitted UsageEvent.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Per-detector PII mask counts (#932) applied to the input.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AIBP-Cloud#562).
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    /// Captured request/response content for content-capturing exporters
    /// (#700, LiteLLM parity: the full response JSON — vectors included —
    /// truncated at the capture cap). `Some` only when an exporter opted
    /// into `content_mode = full`.
    captured_content: Option<CapturedContent>,
    prompt_tokens: u32,
    /// True when `prompt_tokens` came from the local estimator because
    /// the upstream reported no usage (AIBP-Cloud#1074).
    usage_estimated: bool,
    /// The upstream's own `usage.total_tokens`; 0 when it reported none.
    upstream_total_tokens: u32,
    /// `true` when the dispatch produced a real 200 from the upstream
    /// (we have authoritative usage data to attribute). `false` for the
    /// 501-NotImplemented branch where no upstream call was made.
    ///
    /// Explicitly distinguished from `prompt_tokens == 0` so a future
    /// provider that legitimately reports zero tokens on a 200 (empty
    /// input, special billing convention) still gets emitted — the
    /// "no upstream call" channel must not piggyback on a numeric
    /// sentinel that real responses could also produce.
    upstream_called: bool,
}

#[allow(clippy::too_many_arguments)]
