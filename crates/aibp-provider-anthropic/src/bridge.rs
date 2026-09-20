//! `AnthropicBridge` — concrete [`Bridge`] for the Claude Messages API.
//!
//! Mirrors `OpenAiBridge`'s transport shape but differs in three important
//! places:
//!
//! - **Auth header**: `x-api-key: <key>` + `anthropic-version` (Bearer not
//!   accepted).
//! - **Endpoint**: `POST {base}/v1/messages`. We append `/v1/messages`
//!   ourselves because the Model's `api_base` is the host, not the
//!   messages endpoint.
//! - **Stream model**: event-typed SSE where only a couple of variants
//!   yield user-visible chunks. We drive that via `StreamState`.
//!
//! Error mapping is identical to OpenAi — the `BridgeError` contract from
//! PR #6 applies verbatim.

use aibp_gateway::url_cache::cached_endpoint_url;
use aibp_gateway::{
    Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatFormat, ChatResponse,
    SseDecoder, SseEvent,
};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::{header, Client, StatusCode};
use std::time::{Duration, Instant};

use aibp_gateway::media_fetch::{fetch_media_urls, Encoding};
use aibp_gateway::structured_output::{response_into_fake_stream_chunks, unwrap_json_tool_call};

use crate::wire::{
    anthropic_needs_fetch, apply_auto_prompt_caching, build_request, response_into_chat_response,
    split_system_with, structured_output_for, AnthropicResponse, AnthropicStreamEvent, MediaUrls,
    StreamState, StructuredOutput,
};

/// Matches the API header that Anthropic bakes backwards-compat into.
/// Pinned here rather than config-driven so each bridge version ships
/// a known compatible version string; bumping it is a code change.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Fallback host used when the Model doesn't set `api_base` and the
/// Provider enum's default is missing. Real operators set `api_base`
/// on the Model to point at the Anthropic-owned endpoint they use.
pub const ANTHROPIC_DEFAULT_BASE: &str = "https://api.anthropic.com";

pub struct AnthropicBridge {
    client: Client,
    api_version: &'static str,
}

impl AnthropicBridge {
    pub fn new() -> Self {
        Self::with_client(default_client())
    }

    pub fn with_client(client: Client) -> Self {
        Self {
            client,
            api_version: ANTHROPIC_VERSION,
        }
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

    pub fn with_api_version(mut self, v: &'static str) -> Self {
        self.api_version = v;
        self
    }
}

impl Default for AnthropicBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn default_client() -> Client {
    aibp_gateway::client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Path suffixes the Anthropic bridge appends. If an operator
/// accidentally pastes a fuller form into `api_base`, strip the suffix
/// so request building still produces the right URL.
const ANTHROPIC_ENDPOINT_SUFFIXES: &[&str] = &["/v1/messages", "/v1"];

/// Tolerate the common variations of `api_base` an operator might
/// paste for the Anthropic upstream. Accepted forms:
///
/// - `https://api.anthropic.com` (canonical)
/// - `https://api.anthropic.com/` (trailing slash)
/// - `https://api.anthropic.com/v1` (extra `/v1` segment — common copy-paste
///   habit from OpenAI conventions)
/// - `https://api.anthropic.com/v1/messages` (full upstream URL pasted)
///
/// All collapse to the canonical bare host. The bridge then appends
/// `/v1/messages` at request time.
fn normalize_api_base(base: &str) -> String {
    let trimmed = base.trim_end_matches('/');
    for suffix in ANTHROPIC_ENDPOINT_SUFFIXES {
        if let Some(rest) = trimmed.strip_suffix(suffix) {
            return rest.trim_end_matches('/').to_string();
        }
    }
    trimmed.to_string()
}

/// The `apis.messages` base this key declares, or `""`. Feeds the URL
/// cache fingerprint so editing the entry rebuilds the cached URL, the
/// same way editing `api_base` does.
fn declared_messages_base(ctx: &BridgeContext) -> &str {
    ctx.provider_key
        .apis
        .as_ref()
        .and_then(|apis| apis.messages.as_ref())
        .and_then(|entry| entry.base.as_deref())
        .unwrap_or("")
}

/// The verbatim `/v1/messages` and `count_tokens` passthrough builds its
/// URL without this bridge, through `resolve_base_url_for` in
/// `aibp-proxy`'s dispatch module; its `falls_back_to_anthropic_default`
/// states this same fallback plus the `adapter: anthropic` check dispatch
/// applies before an empty-vendor key reaches this bridge. Change the two
/// together, or the translated and the verbatim path send one key to two
/// different hosts.
fn resolve_base(ctx: &BridgeContext) -> Result<String, BridgeError> {
    // A Provider Key that declares `apis.messages` names where the
    // Anthropic wire lives on this upstream, which is where this bridge
    // dispatches — so the declaration has to reach here too, or the
    // `/v1/messages` passthrough and the translated path would send the
    // same upstream route to two different hosts.
    if let Some(base) = ctx
        .provider_key
        .apis
        .as_ref()
        .and_then(|apis| apis.messages.as_ref())
        .and_then(|entry| entry.base.as_deref())
        .map(str::trim)
        .filter(|base| !base.is_empty())
    {
        return Ok(normalize_api_base(base));
    }
    match ctx.provider_key.api_base.as_deref() {
        Some(b) if !b.trim().is_empty() => Ok(normalize_api_base(b.trim())),
        _ => {
            // Family-bridge safety: when `AnthropicBridge` is the
            // family registration (registered via
            // `register_family(Adapter::Anthropic, ...)`) AND the
            // dispatching `ProviderKey.provider` identifies a vendor
            // that ISN'T anthropic, refuse to fall back to
            // `ANTHROPIC_DEFAULT_BASE` — that would silently route the
            // vendor's API key to `api.anthropic.com`. Mirrors the
            // OpenAI-family guard in
            // `crates/aibp-provider-openai/src/bridge.rs::resolve_base`.
            //
            // Pre-Phase-A rows (empty `ProviderKey.provider`) fall
            // through to the historical default-base path unchanged.
            let pk_vendor_raw = ctx.provider_key.provider.as_str();
            let pk_vendor_normalized = pk_vendor_raw.trim().to_ascii_lowercase();
            if !pk_vendor_normalized.is_empty() && pk_vendor_normalized != "anthropic" {
                // Operator-facing detail (route, provider topology,
                // remediation steps) goes to logs only — keep the
                // customer-visible 500 body short and free of
                // internal-product taxonomy (cp-api / adapter_map /
                // provider_metadata field names are not part of any
                // wire contract a customer should depend on).
                tracing::error!(
                    target: "aibp_provider_anthropic::bridge",
                    pk_display_name = %ctx.provider_key.display_name,
                    pk_vendor = %pk_vendor_raw,
                    "provider_key has no api_base; family bridge refusing fallback to \
                     api.anthropic.com. Operator action: populate `api_base` on the \
                     ProviderKey resource (managed deployments: via adapter_map / \
                     provider_metadata.api_base_url on the control plane; standalone: \
                     directly on the resource)."
                );
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "provider_key for vendor {pk_vendor_raw:?} has no upstream base URL \
                     configured"
                )));
            }
            Ok(ANTHROPIC_DEFAULT_BASE.to_string())
        }
    }
}

fn api_key(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    let k = &ctx.provider_key.api_key;
    if k.is_empty() {
        return Err(BridgeError::InvalidUpstreamCredentials(
            "provider_key.api_key is empty".into(),
        ));
    }
    // Reject a secret that can't be a valid `x-api-key` header value
    // (control bytes etc.) up front as customer-fixable config, mirroring
    // the openai / azure bridges — otherwise reqwest's `.header()` fails
    // later with an opaque builder error (#367).
    if header::HeaderValue::from_str(k).is_err() {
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

/// A non-2xx answer from an Anthropic-wire endpoint as a [`BridgeError`]
/// carrying the upstream's own `error.type` and `error.message`, never the
/// raw body as the message. Shared with the proxy's `/v1/messages` and
/// `count_tokens` passthroughs.
pub async fn map_http_error(status: StatusCode, resp: reqwest::Response) -> BridgeError {
    aibp_gateway::capture_upstream_error_http(
        status,
        resp,
        aibp_gateway::UpstreamWire::Anthropic,
        parse_anthropic_error_envelope,
    )
    .await
}

/// Parse the Anthropic error envelope:
///
/// ```json
/// {"type": "error", "error": {"type": "...", "message": "..."}}
/// ```
///
/// Anthropic does not carry `code` or `param` fields — those stay
/// `None`. The translation table at render time derives an OpenAI
/// `code` from `kind` when crossing wire formats.
///
/// Reference: <https://docs.anthropic.com/en/api/errors>
fn parse_anthropic_error_envelope(body: &[u8]) -> Option<aibp_gateway::UpstreamErrorView> {
    #[derive(serde::Deserialize)]
    struct Outer {
        error: Inner,
    }
    #[derive(serde::Deserialize)]
    struct Inner {
        #[serde(rename = "type")]
        kind: Option<String>,
        message: Option<String>,
    }
    let outer: Outer = serde_json::from_slice(body).ok()?;
    Some(aibp_gateway::UpstreamErrorView {
        kind: outer.error.kind,
        message: outer.error.message,
        code: None,
        param: None,
    })
}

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

/// Build this bridge's outbound `HeaderMap`.
///
/// Bridge-owned headers go in FIRST, then the ProviderKey's
/// `request.default_headers` / `request.forward_client_headers` through the
/// shared pipeline: a static operator header cannot displace them, and a
/// forwarded client header displaces only the credential slot it was
/// explicitly pointed at. Building a map rather than chaining
/// `RequestBuilder::header` — which APPENDS — is what keeps a slot both
/// sides name single-valued on the wire.
fn build_request_headers(
    api_key_str: &str,
    api_version: &'static str,
    request_id: &str,
    sse: bool,
    hdr: &aibp_gateway::UpstreamHeaderContext<'_>,
