//! `OpenAiBridge` — concrete [`Bridge`] implementation for OpenAI.
//!
//! Also reusable by OpenAI-compatible providers (DeepSeek, Gemini's
//! OpenAI-compat endpoint) since their request/response wire shapes
//! match the `/chat/completions` surface almost exactly. Those crates
//! can wrap this bridge or construct it with a different `api_base`.
//!
//! Transport layer:
//! - `reqwest::Client` is shared across requests (connection reuse).
//! - `Authorization: Bearer <api_key>` sourced from the
//!   [`aibp_core::Model`]'s `provider_config`.
//! - Timeout comes from `BridgeContext::deadline` when present;
//!   otherwise the request runs to completion.
//!
//! Error mapping:
//! - reqwest transport error → `BridgeError::Transport`
//! - upstream non-2xx → `BridgeError::UpstreamStatus` (4xx passes through,
//!   5xx collapses to 502 via `http_status()` on the proxy side).
//! - malformed JSON from upstream → `BridgeError::UpstreamDecode`
//! - elapsed deadline → `BridgeError::Timeout { elapsed_ms }`

use aibp_core::{RequestOverrides, ResponseOverrides, StreamDoneMarker};
use aibp_gateway::structured_output::close_object_schemas;
use aibp_gateway::url_cache::cached_endpoint_url;
use aibp_gateway::{
    apply_request_headers, Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream,
    ChatFormat, ChatResponse, EmbeddingRequest, EmbeddingResponse, SseDecoder, SseEvent,
    UpstreamHeaderContext,
};
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};
use reqwest::{header, Client, StatusCode};
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::overrides::{
    apply_content_list_to_string, apply_default_body_fields, apply_param_constraints,
    apply_param_renames, apply_stream_done_marker_policy, extract_reasoning_field,
    StreamDoneOutcome,
};
use crate::reasoning::{is_reasoning_model, ReasoningFamily};
use crate::wire::{
    build_request, embed_request_body, embed_response_into, messages_from,
    response_into_chat_response, stream_chunk_into_chat_chunks, DeveloperRoleMode,
    OpenAiEmbedResponse, OpenAiResponse, OpenAiStreamChunk, ToolCallIndexer,
};

/// Whether this dispatch moves a reasoning model's `max_tokens` to
/// `max_completion_tokens`. Only OpenAI's own API defines the second
/// field; an OpenAI-compatible platform serving the same model names
/// (OpenRouter documents only `max_tokens`) gets the field the caller
/// sent.
fn renames_token_cap(ctx: &BridgeContext, upstream: &str) -> bool {
    developer_role_mode(ctx) == DeveloperRoleMode::Preserve
        && is_reasoning_model(ReasoningFamily::Openai, upstream)
}

fn developer_role_mode(ctx: &BridgeContext) -> DeveloperRoleMode {
    let provider = ctx.provider_key.provider.trim();
    // Mirror `resolve_base`: a legacy empty-provider key with no explicit
    // base still reaches `OPENAI_DEFAULT_BASE`, so it must preserve the
    // canonical OpenAI wire role too.
    let uses_default_openai_base = provider.is_empty()
        && ctx
            .provider_key
            .api_base
            .as_deref()
            .is_none_or(|base| base.trim().is_empty());
    if provider.eq_ignore_ascii_case("openai") || uses_default_openai_base {
        DeveloperRoleMode::Preserve
    } else {
        DeveloperRoleMode::MapToSystem
    }
}

/// Default OpenAI upstream host. Used only when `ProviderKey.api_base`
/// is empty AND the dispatching PK identifies the openai vendor — the
/// family-bridge safety guard in `resolve_base` refuses this fallback
/// for any non-openai vendor (would otherwise leak the vendor's API
/// key to api.openai.com).
pub const OPENAI_DEFAULT_BASE: &str = "https://api.openai.com/v1";

/// Path suffixes the bridge appends to `api_base` when building upstream
/// URLs. If an operator accidentally pastes the full upstream URL into
/// `api_base` (e.g. `https://api.openai.com/v1/chat/completions`),
/// strip the suffix so request building still produces a valid URL.
const OPENAI_ENDPOINT_SUFFIXES: &[&str] = &[
    "/chat/completions",
    "/completions",
    "/embeddings",
    "/images/generations",
    "/audio/transcriptions",
    "/audio/translations",
    "/audio/speech",
];

pub struct OpenAiBridge {
    client: Client,
}

impl OpenAiBridge {
    pub fn new() -> Self {
        Self::with_client(default_client())
    }

    pub fn with_client(client: Client) -> Self {
        Self { client }
    }

    /// The client this dispatch runs on: the bridge's shared one, unless
    /// the resolved Provider Key carries its own connection overrides
    /// (TLS trust settings, a name-resolution address).
    fn client_for(&self, ctx: &BridgeContext) -> Client {
        aibp_gateway::upstream_tls::client_for_provider_key(
            &self.client,
            ctx.provider_key.upstream_connection().as_ref(),
        )
    }

    /// Resolve `ProviderKey.api_base` into the canonical base URL the
    /// request handlers append paths onto. Tolerates common operator
    /// mistakes:
    ///
    /// - leading and trailing whitespace
    /// - trailing slash
    /// - accidental endpoint suffix (e.g. `/chat/completions` pasted
    ///   along with the host)
    /// - bare canonical OpenAI host without `/v1` (the bridge adds it)
    ///
    /// `/v1` synthesis happens **only for the canonical OpenAI host**.
    /// Corporate proxies, alternative deployments, and any non-default
    /// path the operator chose on purpose pass through unchanged after
    /// suffix stripping — the operator's intent on a non-canonical
    /// host wins.
    ///
    /// Family-bridge safety: when the dispatching `ProviderKey.provider`
    /// identifies a vendor that ISN'T openai AND `api_base` is empty,
    /// the bridge refuses to fall back to `OPENAI_DEFAULT_BASE` — that
    /// would silently route the vendor's API key to `api.openai.com`.
    /// Closes the openrouter / xai / future-long-tail half of
    /// api7/AIBP-Cloud#417. cp-api must populate `api_base` for every
    /// catalog vendor via adapter_map / provider_metadata.api_base_url.
    ///
    /// The routes that build their URL without this bridge (audio, image
    /// edits, jobs, realtime, responses, messages) resolve through
    /// `falls_back_to_openai_default` in `aibp-proxy`'s dispatch module,
    /// which states this same fallback plus the `adapter: openai` check
    /// that dispatch applies before an empty-vendor key ever reaches this
    /// bridge. Change the two together, or chat and the other routes
    /// disagree about where the same key goes.
    fn resolve_base(&self, ctx: &BridgeContext) -> Result<String, BridgeError> {
        let raw = match ctx.provider_key.api_base.as_deref() {
            Some(b) if !b.trim().is_empty() => b.trim().to_string(),
            _ => {
                // Vendor identity is the open-string `ProviderKey.provider`.
                // Normalize (trim + ascii_lowercase) before comparing so a
                // crafted PK with `"OpenAI"` / `"openai "` cannot bypass
                // the guard.
                let pk_vendor_raw = ctx.provider_key.provider.as_str();
                let pk_vendor_normalized = pk_vendor_raw.trim().to_ascii_lowercase();
                if !pk_vendor_normalized.is_empty() && pk_vendor_normalized != "openai" {
                    // Operator-facing detail (route, provider topology,
                    // remediation steps) goes to logs only — keep the
                    // customer-visible 500 body short and free of
                    // internal-product taxonomy (cp-api / adapter_map /
                    // provider_metadata field names are not part of any
                    // wire contract a customer should depend on).
                    tracing::error!(
                        target: "aibp_provider_openai::bridge",
                        pk_display_name = %ctx.provider_key.display_name,
                        pk_vendor = %pk_vendor_raw,
                        "provider_key has no api_base; family bridge refusing fallback to \
                         api.openai.com. Operator action: populate `api_base` on the \
                         ProviderKey resource (managed deployments: via adapter_map / \
                         provider_metadata.api_base_url on the control plane; standalone: \
                         directly on the resource)."
                    );
                    return Err(BridgeError::InvalidUpstreamConfig(format!(
                        "provider_key for vendor {pk_vendor_raw:?} has no upstream base URL \
                         configured"
                    )));
                }
                return Ok(OPENAI_DEFAULT_BASE.to_string());
            }
        };
        if crate::cohere::is_cohere(&ctx.provider_key.provider) {
            return Ok(format!(
                "{}{}",
                crate::cohere::api_root(strip_known_endpoint(&raw)),
                crate::cohere::COMPATIBILITY_PATH
            ));
        }
        Ok(normalize_api_base(&raw))
    }
}

impl Default for OpenAiBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn default_client() -> Client {
    aibp_gateway::client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Strip a known endpoint suffix from `base`. Idempotent: if no known
/// suffix matches, returns the input with only the trailing slash trimmed.
fn strip_known_endpoint(base: &str) -> &str {
    let trimmed = base.trim_end_matches('/');
    for suffix in OPENAI_ENDPOINT_SUFFIXES {
        if let Some(rest) = trimmed.strip_suffix(suffix) {
            return rest.trim_end_matches('/');
        }
    }
    trimmed
}

/// `api_base` normalization for the OpenAI-compatible family bridge.
///
/// Normalization is intentionally **conservative**: it only
/// synthesizes the `/v1` segment when the operator pasted the bare
/// canonical `https://api.openai.com` host (a common copy-paste
/// habit). Corporate proxies, alternative deployments, and every
/// non-OpenAI vendor's upstream host pass through verbatim after
/// suffix stripping — the operator's path on a non-canonical host
/// is trusted as-is.
///
/// See [`OpenAiBridge::resolve_base`] for accepted forms.
fn normalize_api_base(base: &str) -> String {
    let stripped = strip_known_endpoint(base);
    normalize_canonical_openai(stripped)
}

/// Canonical OpenAI hosts. Both schemes covered for ops convenience —
/// in production only `https://` is meaningful.
const OPENAI_CANONICAL_HOSTS: &[&str] = &["https://api.openai.com", "http://api.openai.com"];

/// Add the canonical `/v1` segment if and only if the operator pasted
/// the bare canonical OpenAI host. Anything past the host root is left
/// as-is so non-default paths the operator chose on purpose win.
fn normalize_canonical_openai(base: &str) -> String {
    for host in OPENAI_CANONICAL_HOSTS {
        if base == *host {
            return format!("{host}/v1");
        }
    }
    base.to_string()
}

fn api_key(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    let k = &ctx.provider_key.api_key;
    if k.is_empty() {
        return Err(BridgeError::InvalidUpstreamCredentials(
            "provider_key.api_key is empty".into(),
        ));
    }
    // Reject a secret that can't be a valid Authorization header value
    // (control bytes etc.) up front as customer-fixable config. Several
    // endpoints build the `Bearer {key}` header inline rather than via
    // build_request_headers, so validating here covers them all (#367).
    if HeaderValue::from_str(k).is_err() {
        return Err(BridgeError::InvalidUpstreamCredentials(
            "provider_key.api_key contains invalid header characters".into(),
        ));
    }
    Ok(k.as_str())
}

fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .model_name
        .as_deref()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
}

async fn map_http_error(status: StatusCode, resp: reqwest::Response) -> BridgeError {
    aibp_gateway::capture_upstream_error_http(
        status,
        resp,
        aibp_gateway::UpstreamWire::OpenAI,
        parse_openai_error_envelope,
    )
    .await
}

/// Parse the canonical OpenAI error envelope:
///
/// ```json
/// {"error": {"message": "...", "type": "...", "code": "...", "param": "..."}}
/// ```
///
/// Returns `None` when the body is not JSON of that shape; the caller
/// falls back to the truncated raw body string for the `message` field
/// and emits a generic `upstream_error` envelope.
///
/// Reference: <https://platform.openai.com/docs/guides/error-codes/api-errors>
fn parse_openai_error_envelope(body: &[u8]) -> Option<aibp_gateway::UpstreamErrorView> {
    #[derive(serde::Deserialize)]
    struct Outer {
        error: Inner,
    }
    // Every field but the message is read leniently: compatible servers
    // send a numeric `code` (`429`) or a non-string `param`, and one such
    // field must not cost the caller the upstream's message.
    #[derive(serde::Deserialize)]
    struct Inner {
        message: Option<String>,
        #[serde(rename = "type", default)]
        kind: Option<Value>,
        #[serde(default)]
        code: Option<Value>,
        #[serde(default)]
        param: Option<Value>,
    }
    fn text(v: Option<Value>) -> Option<String> {
        match v? {
            Value::String(s) => Some(s),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        }
    }
    let outer: Outer = serde_json::from_slice(body).ok()?;
    Some(aibp_gateway::UpstreamErrorView {
        kind: text(outer.error.kind),
        message: outer.error.message,
        code: text(outer.error.code),
        param: text(outer.error.param),
    })
}

/// Wrap a future in the optional deadline. `None` → no timeout.
async fn with_deadline<T, F>(
    deadline: Option<Duration>,
    started: Instant,
    fut: F,
) -> Result<T, BridgeError>
where
    F: std::future::Future<Output = Result<T, BridgeError>>,
{
    match deadline {
        None => fut.await,
        Some(d) => match tokio::time::timeout(d, fut).await {
            Ok(r) => r,
            Err(_) => Err(BridgeError::Timeout {
                elapsed_ms: started.elapsed().as_millis() as u64,
                cause: String::new(),
            }),
        },
    }
}

/// Convert the typed [`build_request`] output to a `serde_json::Value`
/// and apply every [`RequestOverrides`] / [`ResponseOverrides`] field
/// whose primitive lives in [`crate::overrides`]. Issue #302 §5 lays
/// out the apply order: `param_renames` → `param_constraints` →
/// `default_body_fields` (request side), `content_list_to_string`
/// (response side flag, but it transforms the *request* body before
/// send when the upstream only accepts string content per the common
/// gateway convention). Anything not configured is a no-op.
fn prepare_outbound_body<T: serde::Serialize>(
    typed: &T,
    gateway_strict_schema: bool,
    reasoning_model: bool,
    request: Option<&RequestOverrides>,
    response: Option<&ResponseOverrides>,
) -> Result<Value, BridgeError> {
    let mut body = serde_json::to_value(typed)
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?;
    close_strict_response_format_schema(&mut body, gateway_strict_schema);
    apply_outbound_overrides(&mut body, reasoning_model, request, response);
    Ok(body)
}

/// The override pipeline [`prepare_outbound_body`] runs, on a body the
/// caller already owns as a `Value`.
fn apply_outbound_overrides(
    body: &mut Value,
    reasoning_model: bool,
    request: Option<&RequestOverrides>,
    response: Option<&ResponseOverrides>,
) {
    // Before `param_renames`, so an operator's explicit rename wins.
    if reasoning_model {
        crate::reasoning::apply_reasoning_token_cap(body);
    }
    if let Some(r) = request {
        apply_param_renames(body, &r.param_renames);
        if let Some(constraints) = &r.param_constraints {
            apply_param_constraints(body, constraints);
        }
        // A default `max_tokens` fills a cap the caller did not send, so a
        // reasoning model needs it converted as well; a `max_tokens` already
        // present here was put back by the operator's own rename and stays.
        let had_max_tokens = body.get("max_tokens").is_some();
        apply_default_body_fields(body, &r.default_body_fields);
        if reasoning_model && !had_max_tokens {
            crate::reasoning::apply_reasoning_token_cap(body);
        }
    }
    if response.is_some_and(|r| r.content_list_to_string) {
        apply_content_list_to_string(body);
    }
