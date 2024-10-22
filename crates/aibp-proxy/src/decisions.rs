//! `POST /v1/systemone` and `POST /v1/decisions` — structured decision
//! endpoints.
//!
//! The two routes take the same kind of request in two wire formats: the
//! System One format (TypeSafe's `{state, questions: {<name>: …}}`) and
//! OpenAI's Decisions format (`{input, questions: [...]}`). Which upstream
//! serves a request is decided by the resolved target's Provider Key:
//!
//! | provider     | upstream                                           | format     |
//! |--------------|----------------------------------------------------|------------|
//! | `typesafe`   | `{api_base or https://api.typesafe.ai}/v1/systemone` | System One |
//! | `azure`      | Microsoft Foundry `{base}/providers/microsoft/v1/systemone` | System One |
//! | `openrouter` | `{api_base}/systemone`                             | System One |
//! | `openai`     | `{api_base or https://api.openai.com/v1}/decisions` | Decisions  |
//!
//! When the caller's format is the upstream's, the body goes out verbatim
//! with only `model` rewritten and comes back verbatim with only `model`
//! restamped (`model_echo`), so fields this gateway does not know pass in
//! both directions. Otherwise the request and response are converted
//! (`decisions_convert`).
//!
//! Attached guardrails do not run here, and nothing is redacted: that is the
//! product decision for these endpoints (`guardrail_coverage` declares it).

use aibp_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::decisions_convert::{self as convert, DecisionUsage, Json};
use crate::error::ProxyError;
use crate::operation::Surface;
use crate::state::ProxyState;

/// The two decision wire formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    SystemOne,
    Decisions,
}

/// One of the two client-facing routes.
struct Endpoint {
    path: &'static str,
    format: Format,
    surface: Surface,
}

const SYSTEMONE: Endpoint = Endpoint {
    path: "/v1/systemone",
    format: Format::SystemOne,
    surface: crate::operation::SYSTEMONE,
};

const DECISIONS: Endpoint = Endpoint {
    path: "/v1/decisions",
    format: Format::Decisions,
    surface: crate::operation::DECISIONS,
};

/// The providers that serve a decision request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Upstream {
    TypeSafe,
    /// Microsoft Foundry, reached through an `azure` Provider Key.
    Foundry,
    OpenRouter,
    OpenAi,
}

impl Upstream {
    fn of(provider: &str) -> Option<Self> {
        match provider.trim().to_ascii_lowercase().as_str() {
            aibp_core::models::TYPESAFE_PROVIDER => Some(Upstream::TypeSafe),
            "azure" => Some(Upstream::Foundry),
            "openrouter" => Some(Upstream::OpenRouter),
            "openai" => Some(Upstream::OpenAi),
            _ => None,
        }
    }

    fn format(self) -> Format {
        match self {
            Upstream::OpenAi => Format::Decisions,
            Upstream::TypeSafe | Upstream::Foundry | Upstream::OpenRouter => Format::SystemOne,
        }
    }
}

pub async fn systemone(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    handle(&SYSTEMONE, state, auth, client, body).await
}

pub async fn decisions(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    handle(&DECISIONS, state, auth, client, body).await
}

/// What a successful dispatch hands the handler for its telemetry.
struct Success {
    response: Response,
    provider: String,
    model_id: String,
    provider_key_id: String,
    upstream_model: String,
    /// The model name the upstream reported answering with.
    reported_model: String,
    provider_request_id: String,
    usage: DecisionUsage,
    captured_content: Option<CapturedContent>,
}

async fn handle(
    endpoint: &Endpoint,
    state: ProxyState,
    auth: AuthenticatedKey,
    client: ClientContext,
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let started = Instant::now();
    let reject = |err: ProxyError| {
        crate::reject::reject_before_dispatch(
            &state,
            "POST",
            endpoint.path,
            &client.request_id,
            Some(&auth.entry.id),
            started,
            crate::reject::Envelope::OpenAi,
            err,
        )
    };
    let raw = match body {
        Ok(raw) => raw,
        Err(rej) => {
            return reject(crate::error::proxy_error_from_bytes_rejection(
                rej,
                state.request_body_limit_bytes,
            ))
        }
    };
    let doc = match serde_json::from_slice::<Json>(&raw) {
        Ok(doc) => doc,
        Err(_) => {
            return reject(ProxyError::InvalidRequest(
                "invalid JSON request body".into(),
            ))
        }
    };
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();
    let model_name = doc.model().unwrap_or("").to_string();

    let snapshot = state.snapshot.load();
    // No guardrail chain is ever resolved on these endpoints, so the audit
    // the emitters read stays empty.
    let audit = crate::usage_attr::GuardrailAudit::default();
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        endpoint,
        &state,
        &snapshot,
        &auth,
        &client,
        &raw,
        &doc,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            emit_access_log(
                endpoint,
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
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                endpoint.path,
