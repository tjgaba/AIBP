//! Terminal handling for requests rejected BEFORE dispatch.
//!
//! Every dispatching handler ends by emitting one access-log line plus the
//! request metrics for whatever it did. The paths that give up *before*
//! dispatch — the body-cap middleware's `Content-Length` short-circuit and
//! the body-extractor rejection each handler unwraps at its top — used to
//! `return` a bare response instead, so an oversize request was invisible:
//! a caller saw `413`, the operator saw nothing in the access log and no
//! `aibp_proxy_requests_total` sample. "Client reports 413, gateway has no
//! record of the request" was indistinguishable from the request never
//! arriving.
//!
//! Route every pre-dispatch rejection through [`reject_before_dispatch`] so
//! the family can't drift again: the rendered envelope and the telemetry are
//! produced by the same call.

use std::sync::Arc;
use std::time::Instant;

use aibp_core::{ApiKey, ResourceEntry};
use aibp_obs::AccessLog;
use axum::extract::FromRequestParts;
use axum::http::request::Parts;
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;

use crate::error::ProxyError;
use crate::request_id::{new_request_id, RequestId};
use crate::state::ProxyState;
use crate::usage_attr::UNRESOLVED_MODEL_LABEL;

/// Metric `provider` label for a rejection that never reached routing.
/// Matches what the handlers' own pre-dispatch error paths (auth, 404)
/// already record, so the series doesn't fork.
const UNRESOLVED_PROVIDER_LABEL: &str = "unknown";

/// Which wire envelope the caller expects. The Anthropic-protocol routes
/// (`/v1/messages`, `/v1/messages/count_tokens`) must answer in Anthropic
/// shape or the Claude SDK can't parse the error (#336) — the rejection
/// path is no exception.
#[derive(Clone, Copy)]
pub(crate) enum Envelope {
    OpenAi,
    Anthropic,
}

/// Emit the access log + request metrics for a request refused before
/// dispatch, and render `err` into the caller's envelope.
///
/// `api_key_id` is `None` for the middleware short-circuit, which runs
/// ahead of authentication — the request is refused on its declared size
/// alone, before any credential is read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reject_before_dispatch(
    state: &ProxyState,
    method: &str,
    path: &str,
    request_id: &str,
    api_key_id: Option<&str>,
    started: Instant,
    envelope: Envelope,
    err: ProxyError,
) -> Response {
    let status = err.status().as_u16();
    let elapsed = started.elapsed();
    let (error_kind, error) = crate::attempt::access_log_error(&err);
    crate::attribution::emit_access_log(AccessLog {
        method,
        path,
        status,
        latency: elapsed,
        duration: elapsed,
        // Nothing is resolved this early: no upstream was picked, and the
        // body naming the model is exactly what we refused to read.
        provider: None,
        model: None,
        upstream_model: None,
        provider_key_id: None,
        api_key_id,
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        request_id,
        provider_request_id: None,
        served_by_model: None,
        routing_attempt_count: None,
        routing_fallback_count: None,
        error_kind: Some(error_kind),
        error: Some(&error),
        mcp: None,
        cache: None,
        request_body_bytes: None,
        response_body_bytes: None,
    });
    // `path` must be normalized, not passed through: `AibpPath` below hands
    // this the RAW `parts.uri.path()` so the access log can name the
    // malformed segment, and that string is caller-controlled (#451).
    // `request_metrics` keys the LLM-vs-proxy split off the result, so a 413
    // on /v1/chat/completions lands in the same families as the
    // model-not-found the handler itself records.
    crate::request_metrics::record_undispatched(
        state,
        crate::normalize_endpoint_label(path),
        crate::request_metrics::Caller::unattributed(api_key_id),
        crate::request_metrics::Upstream {
            provider: UNRESOLVED_PROVIDER_LABEL,
            model: UNRESOLVED_MODEL_LABEL,
            ..Default::default()
        },
        status,
        elapsed,
    );
    match envelope {
        Envelope::OpenAi => err.into_response(),
        Envelope::Anthropic => err.into_anthropic_response(),
    }
}

