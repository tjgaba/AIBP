//! `VertexBridge` — family Bridge for [`Adapter::Vertex`].
//!
//! Multi-publisher dispatch for Google Vertex AI. The publisher is
//! resolved from the upstream model id and routed to a per-publisher
//! wire path. **Currently wired:** `google` (Gemini) chat + streaming
//! (`:generateContent` / `:streamGenerateContent`); `anthropic`
//! (Claude) chat + streaming via `:rawPredict` / `:streamRawPredict`
//! (Anthropic Messages wire); the **OpenAI-compatible MaaS family**
//! (Llama, DeepSeek, Qwen, gpt-oss, MiniMax, Moonshot, Z.ai) chat +
//! streaming via the OpenAI shim (`endpoints/openapi/chat/completions`);
//! and **Mistral** (`mistralai`) + **AI21 Jamba** (`ai21`) chat +
//! streaming via the partner `:rawPredict` / `:streamRawPredict` URL with
//! an OpenAI-compatible body (model in BOTH the URL and the body). All
//! five Vertex publisher rails are now wired.
//!
//! Credentials: `ProviderKey.api_key` is a JSON-encoded
//! `{access_token, project, region}` struct. The `access_token` is
//! a pre-minted GCP OAuth2 bearer (operator-managed refresh; D5.1
//! follow-up adds in-process JWT-signing).
//!
//! URL pattern (Gemini, `generateContent`):
//! `https://<region>-aiplatform.googleapis.com/v1/projects/<project>/
//!  locations/<region>/publishers/google/models/<model>:generateContent`
//! (host `https://aiplatform.googleapis.com` when `<region>` is `global`,
//! `https://aiplatform.<region>.rep.googleapis.com` for a multi-region
//! location such as `us` or `eu`)

use aibp_gateway::{
    chat::ChatChoice,
    sse::{SseDecoder, SseEvent},
    structured_output::{
        apply_schema_limits, json_schema_from_response_format, response_into_fake_stream_chunks,
        unwrap_json_tool_call, GEMINI_OPENAPI_SCHEMA_LIMITS,
    },
    Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatDelta, ChatFormat,
    ChatMessage, ChatResponse, EmbeddingObject, EmbeddingRequest, EmbeddingResponse,
    EmbeddingUsage, EmbeddingUsageSource, EmbeddingVector, FinishReason, Role, UsageStats,
};
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};
use reqwest::{header, Client, StatusCode};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};

use aibp_gateway::content_part::{
    check_tool_result_parts, display_uri, translate_user_parts, Media, MediaSource,
};
use aibp_gateway::media_fetch::{fetch_media_urls, Encoding, FetchedMedia};

use crate::gemini_tools::{
    function_call_parts, function_response_part, gemini_2_5, gemini_3_or_newer, gemini_model_name,
    gemini_tool_config, gemini_tools, tool_call_from_function_call, GeminiFunctionCall,
};
use crate::token_mint::{ServiceAccountKey, TokenMinter};
use crate::wire;

#[path = "native.rs"]
mod native;

// Claude on Vertex reuses the shared Anthropic Messages serializer +
// response decoder (the same `wire` items the Bedrock `/invoke` path
// reuses). The Vertex `:rawPredict` body is Anthropic Messages JSON
// minus `model`/`stream` plus a Vertex-specific `anthropic_version`;
// `:streamRawPredict` keeps `stream: true` in the body and emits native
// Anthropic SSE, decoded by the shared `AnthropicStreamEvent` +
// `StreamState` (the same decoder the direct Anthropic bridge uses).
use aibp_provider_anthropic::wire::{
    anthropic_needs_fetch, apply_auto_prompt_caching, build_request as build_anthropic_request,
    response_into_chat_response, retain_cache_control_fields, split_system_with,
    structured_output_for, AnthropicResponse, AnthropicStreamEvent, MediaUrls, StreamState,
    StructuredOutput,
};

// Llama + the OpenAI-compatible MaaS family on Vertex use the OpenAI
// chat-completions shim, so reuse the OpenAI request serializer +
// response/stream decoders verbatim — the wire matches direct OpenAI.
use aibp_provider_openai::wire::{
    build_request as build_openai_request, messages_from as openai_messages_from,
    response_into_chat_response as openai_response_into_chat_response,
    stream_chunk_into_chat_chunks as openai_stream_chunk_into_chat_chunks, DeveloperRoleMode,
    OpenAiResponse, OpenAiStreamChunk, ToolCallIndexer,
};

// Per-`ProviderKey` request/response override pipeline (#302 §5 / #339).
// The Vertex bridge mirrors `OpenAiBridge`'s apply order exactly and reuses
// the same primitives, so cp-api captures a provider's quirks once and every
// adapter honours the same wire shape. All primitives are no-ops when the
// targeted keys are absent, so they are safe to call uniformly across the
// five publisher rails (the Gemini `contents` shape simply does not match the
// OpenAI-style top-level keys the request transforms look for).
use aibp_gateway::{apply_request_headers, ServiceTier, UpstreamHeaderContext};
use aibp_provider_openai::overrides::{
    apply_content_list_to_string, apply_default_body_fields, apply_param_constraints,
    apply_param_renames,
};

/// `anthropic_version` value Vertex's Claude `:rawPredict` endpoint
/// requires in the request body. Distinct from the Bedrock value
/// (`bedrock-2023-05-31`). Per Google's Vertex AI Claude reference
/// <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/use-claude>.
const VERTEX_ANTHROPIC_VERSION: &str = "vertex-2023-10-16";

/// Family Bridge for Google Vertex AI.
pub struct VertexBridge {
    client: Client,
    /// Static `name()` returned to the Hub. Stable across upgrades so
    /// metrics dashboards keep their existing `provider="vertex"`
    /// filters working.
    name: &'static str,
    /// In-process GCP OAuth2 token minter + cache. Used only on the
    /// `service_account_json` secret path; the pre-minted-token path
    /// bypasses this entirely. Wrapped in `Arc` so the bridge stays
    /// `Clone`-friendly for callers that share it across Hub registrations.
    token_minter: Arc<TokenMinter>,
    /// Test-only Vertex API base override (e.g. wiremock URI). When
    /// set, replaces the canonical `<region>-aiplatform.googleapis.com`
    /// host so wiremock can stand in.
    #[cfg(test)]
    api_base_override: Option<String>,
}

impl VertexBridge {
    /// Construct a Vertex bridge with the canonical name `"vertex"`.
    pub fn new() -> Self {
        Self::with_client(default_client())
    }

    /// Construct with a caller-supplied [`reqwest::Client`]. Useful
    /// when downstream callers want to share a connection pool.
    pub fn with_client(client: Client) -> Self {
        Self {
            token_minter: Arc::new(TokenMinter::new(client.clone())),
            client,
            name: "vertex",
            #[cfg(test)]
            api_base_override: None,
        }
    }

    /// The client this dispatch runs on: the bridge's shared one, unless
    /// the resolved Provider Key carries its own connection overrides
    /// (TLS trust settings, a name-resolution address). The token
    /// minter deliberately keeps the shared client — it talks to the
    /// identity provider, not to the key's `api_base`, and an override
    /// declared for the model endpoint says nothing about that host.
    fn client_for(&self, ctx: &BridgeContext) -> Client {
        aibp_gateway::upstream_tls::client_for_provider_key(
            &self.client,
            ctx.provider_key.upstream_connection().as_ref(),
        )
    }

    /// Test-only seam: replace the canonical Vertex host with this
    /// URL (e.g. a wiremock URI). Credentials, project, region,
    /// SDK-equivalent URL stitching all run normally; only the
    /// destination host is different.
    #[cfg(test)]
    pub(crate) fn with_api_base_override(mut self, url: impl Into<String>) -> Self {
        self.api_base_override = Some(url.into());
        self
    }

    /// Test-only seam: replace the SA `token_uri` host on the
    /// internal token minter. Used by the SA-flow tests to redirect
    /// JWT-bearer assertions to a wiremock endpoint.
    #[cfg(test)]
    pub(crate) fn with_token_endpoint_override(mut self, url: impl Into<String>) -> Self {
        let new_minter = TokenMinter::new(self.client.clone()).with_token_endpoint_override(url);
        self.token_minter = Arc::new(new_minter);
        self
    }

    /// Resolve the base host the bridge POSTs to.
    ///
    /// Precedence (highest first):
    ///   1. `#[cfg(test)]` `Self::with_api_base_override` — test seam.
    ///   2. `ProviderKey.api_base` — production override for
    ///      corporate-proxy / private-VPC / mock deployments. The
    ///      operator-supplied value is trimmed and any trailing `/`
    ///      is stripped so `chat_gemini`'s URL stitching produces
    ///      a single-slash separator.
    ///   3. Canonical `https://<region>-aiplatform.googleapis.com`;
    ///      `https://aiplatform.googleapis.com` for region `global`, and
    ///      `https://aiplatform.<region>.rep.googleapis.com` for a
    ///      multi-region location (`us`, `eu`).
    ///
    /// Mirrors the Bedrock bridge's `endpoint_url` precedence
    /// (`crates/aibp-provider-bedrock/src/bridge.rs::build_client_from_ctx`).
    /// Fixes api7/ai-gateway#390 — pre-fix production builds
    /// silently dropped `ProviderKey.api_base` for Vertex, so a BYO
    /// operator's corporate-proxy URL was ignored.
    ///
    /// **Validation of `ProviderKey.api_base`** (PR #392 audit MEDIUM-1):
    /// the operator-supplied override is interpolated directly into
    /// the URL template, so we reject classes of input that the
    /// bridge cannot safely concatenate or that would shadow auth:
    ///   - non-`http(s)` schemes (no `file://`, `gs://`, etc.)
    ///   - `?` query string (would silently merge with the streaming
    ///     `?alt=sse` the bridge appends)
    ///   - `#` fragment (no meaningful semantic for an upstream POST)
    ///
    /// Mirrors the Azure-OpenAI sibling fix (#391) which rejects the
    /// same classes. Errors surface as `BridgeError::Config` so the
    /// operator sees an actionable message instead of a silent
    /// fall-through-to-canonical (which is what the original #390 bug
    /// was — exactly what we don't want to bring back).
    /// The id this request's endpoint URLs are cached under, or `""` to
    /// bypass the cache.
    ///
    /// The test-only `api_base_override` shadows `provider_key.api_base`
    /// inside [`Self::resolve_api_base`] without being one of the
    /// fingerprint inputs, so a row built under one override could answer
    /// under another — a wiremock port belonging to a server an earlier
    /// test already dropped. Bypassing keeps the seam invisible to the
    /// cache, the way the Azure bridge's URL override does.
    fn url_cache_key<'a>(&self, ctx: &'a BridgeContext) -> &'a str {
        #[cfg(test)]
        if self.api_base_override.is_some() {
            return "";
        }
        &ctx.provider_key_id
    }

    fn resolve_api_base(
        &self,
        region: &str,
        ctx_api_base: Option<&str>,
    ) -> Result<String, BridgeError> {
        #[cfg(test)]
        if let Some(b) = &self.api_base_override {
            return Ok(b.clone());
        }
        if let Some(b) = ctx_api_base.map(str::trim).filter(|s| !s.is_empty()) {
            if !(b.starts_with("https://") || b.starts_with("http://")) {
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "vertex provider_key api_base must use http:// or https:// scheme, got {b:?}",
                )));
            }
            if b.contains('?') {
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "vertex provider_key api_base must not contain a query string (the bridge \
                     appends `?alt=sse` on streaming; an operator query would silently merge), \
                     got {b:?}",
                )));
            }
            if b.contains('#') {
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "vertex provider_key api_base must not contain a fragment, got {b:?}",
                )));
            }
            // Reject an embedded path component — only `scheme://host[:port]`
            // is a valid origin. A bare trailing slash is fine (trimmed
            // below); a real path segment (e.g. `.../evil`) would silently
            // redirect every upstream call onto the wrong path, so fail fast
            // with a clear Config error. Backslashes are rejected too: the
            // WHATWG URL parser the HTTP client uses normalizes `\` to `/` on
            // http(s) URLs, so `host\evil` injects a path exactly like
            // `host/evil`. Audit #434 LOW-1 / #435 (+ #464 audit MEDIUM).
            let after_scheme = b
                .split_once("://")
                .map(|(_, rest)| rest)
                .unwrap_or(b)
                .trim_end_matches('/');
            if after_scheme.contains('/') || after_scheme.contains('\\') {
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "vertex provider_key api_base must be a bare origin \
                     (scheme://host[:port]) with no path, got {b:?}",
                )));
            }
            return Ok(b.trim_end_matches('/').to_string());
        }
        // Only a regional location (`us-central1`) prefixes the host; the
        // global location and the multi-region ones (`us`, `eu`) do not.
        if region == "global" {
            return Ok("https://aiplatform.googleapis.com".to_string());
        }
        if !region.contains('-') {
            return Ok(format!("https://aiplatform.{region}.rep.googleapis.com"));
        }
        Ok(format!("https://{region}-aiplatform.googleapis.com"))
    }
}

impl Default for VertexBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn default_client() -> Client {
    aibp_gateway::client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// The set of Vertex publishers we dispatch to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexPublisher {
    /// `publishers/google/models/gemini-*` — Google's own Gemini line.
    Google,
    /// `publishers/anthropic/models/claude-*` — Anthropic models hosted
    /// on Vertex. Wire shape is `rawPredict`, not canonical Anthropic
    /// Messages.
    Anthropic,
    /// The OpenAI-compatible MaaS family on Vertex — Meta Llama,
    /// DeepSeek, Qwen, gpt-oss, MiniMax, Moonshot, Z.ai. These do NOT
    /// use a `publishers/<vendor>/...:rawPredict` URL; Vertex exposes
    /// them through a single OpenAI chat-completions shim at
    /// `endpoints/openapi/chat/completions` (the model id goes in the
    /// request body, not the URL). One wire shape serves the whole
    /// family, so adding a new MaaS vendor is a resolver-prefix add.
    /// <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/llama#openai>
    OpenAiCompat,
    /// `publishers/mistralai/models/mistral-*` — Mistral on Vertex
    /// (OpenAI-compatible body over the `:rawPredict` rail).
    Mistral,
    /// `publishers/ai21/models/jamba-*` — AI21 Jamba family
    /// (OpenAI-compatible body over the `:rawPredict` rail).
    Ai21,
}

impl VertexPublisher {
    /// Resolve the publisher from the upstream model id.
    pub fn from_upstream_id(upstream_id: &str) -> Option<Self> {
        let lower = upstream_id.to_ascii_lowercase();
        if lower.starts_with("gemini-") {
            Some(Self::Google)
        } else if lower.starts_with("claude-") {
            Some(Self::Anthropic)
        } else if lower.starts_with("meta/")
            || lower.starts_with("llama")
            || lower.starts_with("deepseek")
            || lower.starts_with("qwen")
            || lower.starts_with("openai/gpt-oss")
            || lower.starts_with("minimaxai/")
            || lower.starts_with("moonshotai/")
            || lower.starts_with("zai-org/")
        {
            // The OpenAI-shim MaaS family. Prefix set mirrors the
            // documented Vertex Model Garden MaaS models served via the
            // OpenAI chat-completions endpoint; Mistral / AI21 are
            // deliberately excluded (they use `rawPredict`, handled by
            // their own arms below).
            Some(Self::OpenAiCompat)
        } else if lower.starts_with("mistral-") || lower.starts_with("codestral-") {
            Some(Self::Mistral)
        } else if lower.starts_with("jamba-") {
            Some(Self::Ai21)
        } else {
            None
        }
    }

    /// The `publishers/<tag>` URL segment Vertex expects.
    ///
    /// **Returns `None` for [`Self::OpenAiCompat`]** — the MaaS family
    /// uses the OpenAI shim at `endpoints/openapi/chat/completions`,
    /// which carries no `publishers/<vendor>/...` segment.
    pub fn url_segment(self) -> Option<&'static str> {
        Some(match self {
            Self::Google => "publishers/google",
            Self::Anthropic => "publishers/anthropic",
            Self::Mistral => "publishers/mistralai",
            Self::Ai21 => "publishers/ai21",
            Self::OpenAiCompat => return None,
        })
    }
}

fn json_type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

/// `ProviderKey.api_key` schema for a Vertex provider key.
///
/// Convention: GCP credentials are JSON-encoded into the `secret`
/// field. The operator chooses ONE of two credential modes:
///
/// 1. **Pre-minted token** — set `access_token`; operator manages
///    refresh (GCP token TTL ~1h). Backward-compatible with the
///    original D5.2.a schema; useful for short-lived testing
///    rigs and for operators who already have a token-mint pipeline.
///
/// 2. **In-process SA mint** (D5.1) — set `service_account_json`
///    to the full GCP service-account JSON key. The bridge signs a
///    JWT with the SA's RSA private key, exchanges it for an OAuth2
///    access token via the SA's `token_uri`, and caches it
///    in-process with TTL refresh.
///
/// Exactly one of the two must be set. Setting both — or neither —
/// fails at parse time so the operator gets an actionable error
/// before the first chat.
#[derive(Debug, Deserialize)]
struct VertexSecret {
    /// Pre-minted GCP OAuth2 access token (operator manages refresh).
    /// Mutually exclusive with `service_account_json`.
    #[serde(default)]
    access_token: Option<String>,
    /// GCP service-account JSON key (the on-disk shape `gcloud iam
    /// service-accounts keys create` emits). When present, the bridge
    /// mints + caches tokens in-process. Mutually exclusive with
    /// `access_token`.
    #[serde(default)]
    service_account_json: Option<ServiceAccountKey>,
    /// GCP project id (numeric or named, e.g. `my-org-prod`).
    project: String,
    /// GCP region the Vertex AI deployment targets
    /// (e.g. `us-central1`, `europe-west4`).
    region: String,
}

impl VertexSecret {
    /// Parse the JSON-encoded credential blob and validate the
    /// mutually-exclusive credential modes.
    ///
    /// **Audit-aware:** error messages MUST NOT echo raw secret
    /// bytes (serde error messages can leak partial content via
    /// "invalid character X at position N").
    fn parse(secret: &str) -> Result<Self, BridgeError> {
        if secret.trim().is_empty() {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "vertex provider_key.api_key is empty — \
                 expected JSON with project, region, and either access_token \
                 or service_account_json"
                    .into(),
            ));
        }
        const SHAPE: &str = "{project, region, and either access_token or service_account_json}";
        let value: serde_json::Value = serde_json::from_str(secret).map_err(|_e| {
            BridgeError::InvalidUpstreamCredentials(format!(
                "vertex provider_key.api_key must be valid JSON: {SHAPE}"
            ))
        })?;
        let Some(fields) = value.as_object() else {
            return Err(BridgeError::InvalidUpstreamCredentials(format!(
                "vertex provider_key.api_key must be a JSON object: {SHAPE}"
            )));
        };
        // Name the offending field: a type error from serde would either be
        // too generic or quote the value, which may be secret material.
        for (field, required) in [("project", true), ("region", true), ("access_token", false)] {
            match fields.get(field) {
                None if required => {
                    return Err(BridgeError::InvalidUpstreamCredentials(format!(
                        "vertex provider_key.api_key.{field} is missing: {SHAPE}"
                    )));
                }
                None | Some(serde_json::Value::String(_)) => {}
                Some(serde_json::Value::Null) if !required => {}
                Some(other) => {
                    return Err(BridgeError::InvalidUpstreamCredentials(format!(
                        "vertex provider_key.api_key.{field} must be a string, got {}",
                        json_type_name(other)
                    )));
                }
            }
        }
        match fields.get("service_account_json") {
            None | Some(serde_json::Value::Null | serde_json::Value::Object(_)) => {}
            Some(other) => {
                return Err(BridgeError::InvalidUpstreamCredentials(format!(
                    "vertex provider_key.api_key.service_account_json must be a JSON \
                     object (the contents of the service-account key file), got {}",
                    json_type_name(other)
                )));
            }
        }
        let has_sa = fields
            .get("service_account_json")
            .is_some_and(serde_json::Value::is_object);
        let parsed: VertexSecret = serde_json::from_value(value).map_err(|_e| {
            BridgeError::InvalidUpstreamCredentials(if has_sa {
                "vertex provider_key.api_key.service_account_json must be a \
                 service-account key object with string fields type, private_key, \
                 client_email and token_uri"
                    .into()
            } else {
                format!("vertex provider_key.api_key must be {SHAPE}")
            })
        })?;
        // Enforce mutual exclusion. Both-set is suspect (which one
        // wins?); neither-set is unusable. Empty-string token is a
        // distinct error so the operator gets a clearer message than
        // generic "neither set".
        if parsed.access_token.as_deref().is_some_and(str::is_empty) {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "vertex provider_key.api_key.access_token is empty".into(),
            ));
        }
        let has_token = parsed
            .access_token
            .as_deref()
            .is_some_and(|t| !t.is_empty());
        let has_sa = parsed.service_account_json.is_some();
        if has_token && has_sa {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "vertex provider_key.api_key must set exactly one of access_token \
                 or service_account_json (both were provided)"
                    .into(),
            ));
        }
        if !has_token && !has_sa {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "vertex provider_key.api_key must set either access_token or \
                 service_account_json (neither was provided)"
                    .into(),
            ));
        }
        // Validate the SA shape eagerly if present so the operator
        // hits the actionable error at parse, not at first chat.
        if let Some(sa) = &parsed.service_account_json {
            sa.validate()?;
        }
        Ok(parsed)
    }

    /// Resolve the bearer token to use on this request. Returns the
    /// pre-minted token verbatim if set; otherwise mints (or pulls
    /// from cache) via the bridge's [`TokenMinter`].
    async fn resolve_access_token(&self, minter: &TokenMinter) -> Result<String, BridgeError> {
        if let Some(token) = &self.access_token {
            return Ok(token.clone());
        }
        if let Some(sa) = &self.service_account_json {
            return minter.get_token(sa).await;
        }
        // parse() rejects neither-set, so this is unreachable in
        // practice — keep the explicit error for defense in depth.
        Err(BridgeError::Config(
            "internal: VertexSecret has neither token nor SA after parse".into(),
        ))
    }
}

/// Validate that a path token (project id, region, model name) is
/// safe to interpolate into the Vertex URL. GCP project ids are
/// `[a-z][a-z0-9-]{4,28}[a-z0-9]`; region names are
/// `[a-z]+[0-9]+(-[a-z])?`; model names are vendor-pinned strings.
/// Reject `?`, `#`, `/`, whitespace, `..` so a malicious model_name
/// can't redirect dispatch.
fn validate_url_token(name: &str, value: &str) -> Result<(), BridgeError> {
    if value.is_empty() {
        return Err(BridgeError::Config(format!(
            "vertex {name} is empty (expected an identifier)"
        )));
    }
    if value.contains('/')
        || value.contains('?')
        || value.contains('#')
        || value.contains(' ')
        || value.contains('\t')
        || value.contains('\n')
        || value.contains("..")
    {
        return Err(BridgeError::Config(format!(
            "vertex {name} {value:?} contains URL-control characters — \
             reject `/`, `?`, `#`, whitespace, `..`"
        )));
    }
    Ok(())
}

/// Pull the upstream model id off the BridgeContext.
fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .model_name
        .as_deref()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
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

/// Map an upstream HTTP error to a [`BridgeError::UpstreamStatus`]
/// carrying Vertex's own error message. The upstream's `error.status` (a
/// gRPC canonical code such as `"RESOURCE_EXHAUSTED"`) is read into
/// [`UpstreamErrorView::kind`] so the envelope-translation layer can derive
/// an OpenAI `code`.
async fn map_http_error(status: StatusCode, resp: reqwest::Response) -> BridgeError {
    let retry_after = aibp_gateway::parse_retry_after(resp.headers());
    let is_json = aibp_gateway::response_is_json(&resp);
    let body =
        aibp_gateway::read_body_capped(resp, aibp_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES).await;
    // Skip the serde parse on non-JSON bodies (HTML / text error pages
    // from a fronting WAF or load balancer). Same guard as
    // `capture_upstream_error_http`.
    let kind = is_json.then(|| parse_vertex_error_status(&body)).flatten();
    let message = aibp_gateway::upstream_error_message(&body);
    let parsed = kind.as_ref().map(|_| {
        Box::new(aibp_gateway::UpstreamErrorView {
            kind: kind.clone(),
            message: (!message.is_empty()).then(|| message.clone()),
            code: None,
            param: None,
        })
    });
    BridgeError::UpstreamStatus {
        status: status.as_u16(),
        message,
        parsed,
        wire: aibp_gateway::UpstreamWire::Vertex,
        retry_after,
    }
}

/// Extract just the `error.status` field (the gRPC canonical code) from
/// a Vertex error body. The body shape is
/// `{"error": {"code": int, "message": "...", "status": "...", "details": [...]}}`
/// per <https://cloud.google.com/apis/design/errors>. Returns `None`
/// when the body is not JSON of that shape.
fn parse_vertex_error_status(body: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Outer {
        error: Inner,
    }
    #[derive(serde::Deserialize)]
    struct Inner {
        status: Option<String>,
    }
    let outer: Outer = serde_json::from_slice(body).ok()?;
    outer.error.status
}

/// Parse one OpenAI-shaped SSE `data:` payload from a Vertex shim /
/// partner stream, surfacing an in-band `{"error":...}` frame as the
/// typed [`BridgeError::UpstreamInBand`] instead of a decode failure.
/// `context` prefixes the decode-error message exactly as before.
fn parse_vertex_openai_stream_payload(
    data: &str,
    context: &str,
) -> Result<OpenAiStreamChunk, BridgeError> {
    serde_json::from_str(data).map_err(|e| {
        aibp_gateway::capture_in_band_error(data, aibp_gateway::UpstreamWire::Vertex)
            .unwrap_or_else(|| BridgeError::UpstreamDecode(format!("{context}: {e}")))
    })
}

/// Same probe for a Gemini `streamGenerateContent?alt=sse` payload —
/// Google reports mid-stream failures as a `{"error":{code,message,
/// status}}` frame inside the committed 200 stream.
///
/// Unlike the OpenAI chunk shape, [`GeminiGenerateContentResponse`] is
/// fully defaultable, so an error frame would *successfully* parse as
/// an empty response and be silently swallowed — the probe must run
/// before the chunk parse, not on its failure. The `contains` guard
/// keeps the extra parse off the hot path.
fn parse_vertex_gemini_stream_payload(
    data: &str,
    context: &str,
) -> Result<GeminiGenerateContentResponse, BridgeError> {
    if data.contains("\"error\"") {
        if let Some(e) =
            aibp_gateway::capture_in_band_error(data, aibp_gateway::UpstreamWire::Vertex)
        {
            return Err(e);
        }
    }
    serde_json::from_str(data).map_err(|e| BridgeError::UpstreamDecode(format!("{context}: {e}")))
}

#[async_trait]
impl Bridge for VertexBridge {
    fn name(&self) -> &'static str {
        self.name
    }

    fn wire_protocol(&self) -> &'static str {
        aibp_core::Adapter::Vertex.wire_protocol()
    }

    fn reads_cache_markers(&self, ctx: &BridgeContext) -> bool {
        upstream_model(ctx).is_ok_and(|id| {
            VertexPublisher::from_upstream_id(id) == Some(VertexPublisher::Anthropic)
        })
    }

    async fn chat(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        self.chat_cow(std::borrow::Cow::Borrowed(req), ctx).await
    }

    fn serves_anthropic_messages(&self, upstream_model: &str) -> bool {
        native::serves_anthropic_messages(upstream_model)
    }

    async fn anthropic_messages(
        &self,
        body: serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<aibp_gateway::NativeMessages, BridgeError> {
        self.native_messages(body, ctx).await
    }

    async fn anthropic_count_tokens(
        &self,
        body: serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<serde_json::Value, BridgeError> {
        self.native_count_tokens(body, ctx).await
    }

    async fn chat_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        let upstream_id = upstream_model(ctx)?;
        let publisher = VertexPublisher::from_upstream_id(upstream_id).ok_or_else(|| {
            BridgeError::Config(format!(
                "vertex publisher unknown for upstream model id {upstream_id:?}; \
                 expected one of gemini-* / claude-* / meta/llama-* or llama* / \
                 mistral-* / jamba-*"
            ))
        })?;
        let _ = wire::reserved_query_params();
        // The thought signature in a tool call id is for Gemini alone.
        let req = match publisher {
            VertexPublisher::Google => req,
            _ => aibp_gateway::tool_calls::chat_without_thought_signatures(req),
        };

        match publisher {
            VertexPublisher::Google | VertexPublisher::Anthropic => {
                // Gemini and Claude take tools, not the legacy fields.
                let (req, legacy) = aibp_gateway::tool_calls::legacy_functions_as_tools(req)?;
                let resp = if publisher == VertexPublisher::Google {
                    self.chat_gemini(req, ctx, upstream_id).await
                } else {
                    self.chat_anthropic(req, ctx, upstream_id).await
                };
                resp.map(|resp| legacy.reply(resp))
            }
            VertexPublisher::OpenAiCompat => self.chat_openai_shim(req, ctx, upstream_id).await,
            VertexPublisher::Mistral | VertexPublisher::Ai21 => {
                self.chat_mistral_ai21(req, ctx, upstream_id, publisher)
                    .await
            }
        }
    }

    async fn chat_stream(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        self.chat_stream_cow(std::borrow::Cow::Borrowed(req), ctx)
            .await
    }

    async fn chat_stream_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        let upstream_id = upstream_model(ctx)?;
        let publisher = VertexPublisher::from_upstream_id(upstream_id).ok_or_else(|| {
            BridgeError::Config(format!(
                "vertex publisher unknown for upstream model id {upstream_id:?}; \
                 expected one of gemini-* / claude-* / meta/llama-* or llama* / \
                 mistral-* / jamba-*"
            ))
        })?;
        // The thought signature in a tool call id is for Gemini alone.
        let req = match publisher {
            VertexPublisher::Google => req,
            _ => aibp_gateway::tool_calls::chat_without_thought_signatures(req),
        };
        // Gemini and Claude take tools, not the legacy fields.
        let (req, legacy) = match publisher {
            VertexPublisher::Google | VertexPublisher::Anthropic => {
                aibp_gateway::tool_calls::legacy_functions_as_tools(req)?
            }
            _ => (req, Default::default()),
        };
        // The Claude tool route's JSON only exists once the synthetic
        // tool call has been assembled, so it cannot be streamed as it
        // arrives. Run the request non-streaming and fake-stream the
        // translated result: the client sees an ordinary chunk sequence,
        // and usage rides its own terminal chunk exactly as on a real
        // stream. Gemini never takes that route — its structured output
        // is native — and the OpenAI-shim publishers speak
        // `response_format` natively.
        if publisher == VertexPublisher::Anthropic
            && matches!(
                structured_output_for(&req, upstream_id),
                StructuredOutput::Tool(_)
            )
        {
            // The leg is not streaming, so it runs under the budget a
            // non-streaming call would have got — the streaming budget
            // this context carries bounds a chunk gap, not a completion.
            let chunks = response_into_fake_stream_chunks(
                self.chat_cow(req, &ctx.non_streaming_ctx()).await?,
            );
            return Ok(
                legacy.reply_stream(Box::pin(futures::stream::iter(chunks.into_iter().map(Ok))))
            );
        }
        let stream = match publisher {
            VertexPublisher::Google => self.chat_gemini_stream(req, ctx, upstream_id).await,
            VertexPublisher::OpenAiCompat => {
                self.chat_openai_shim_stream(req, ctx, upstream_id).await
            }
            VertexPublisher::Anthropic => self.chat_anthropic_stream(req, ctx, upstream_id).await,
            VertexPublisher::Mistral | VertexPublisher::Ai21 => {
                self.chat_mistral_ai21_stream(req, ctx, upstream_id, publisher)
                    .await
            }
        };
        stream.map(|stream| legacy.reply_stream(stream))
    }

    /// Native Vertex embeddings (#723): google-publisher `:predict`
    /// with the text-embedding `instances` shape — LiteLLM
    /// `VertexEmbedding` (`vertex_embeddings/embedding_handler.py`)
    /// parity. Every embedding model on this adapter is a
    /// google-publisher surface (the Claude / MaaS publishers expose
    /// no embeddings), so there is no publisher dispatch here.
    async fn embed(
        &self,
        req: &EmbeddingRequest,
        ctx: &BridgeContext,
    ) -> Result<EmbeddingResponse, BridgeError> {
        req.require_text_input()?;
        let upstream_id = upstream_model(ctx)?;
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        validate_url_token("upstream_id", upstream_id)?;

        let url = aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/google-predict",
            upstream_id,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || {
                let base =
                    self.resolve_api_base(&creds.region, ctx.provider_key.api_base.as_deref())?;
                Ok::<_, BridgeError>(format!(
                    "{base}/v1/projects/{project}/locations/{region}/publishers/google/models/{model}:predict",
                    project = creds.project,
                    region = creds.region,
                    model = upstream_id,
                ))
            },
        )?;

        let body = {
            let instances: Vec<serde_json::Value> = req
                .input
                .iter()
                .map(|text| serde_json::json!({"content": text}))
                .collect();
            let mut body = serde_json::json!({"instances": instances});
            if let Some(dims) = req.dimensions {
                body["parameters"] = serde_json::json!({"outputDimensionality": dims});
            }
            apply_body_overrides(&mut body, ctx);
            outbound_bytes(&body)?
        };

        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let started = Instant::now();
        let model_echo = req.model.clone();

        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aibp_gateway::send_error)?;
            aibp_gateway::note_upstream_response(resp.headers());
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }
            let parsed: VertexPredictEmbeddingsResponse = resp
                .json()
                .await
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;

            let mut data = Vec::with_capacity(parsed.predictions.len());
            let mut prompt_tokens: u64 = 0;
            let mut usage_reported = !parsed.predictions.is_empty();
            for (i, p) in parsed.predictions.into_iter().enumerate() {
                if let Some(token_count) = p
                    .embeddings
                    .statistics
                    .as_ref()
                    .and_then(|stats| stats.token_count)
                {
                    prompt_tokens += token_count;
                } else {
                    usage_reported = false;
                }
                data.push(EmbeddingObject {
                    index: i as u32,
                    object: "embedding".to_string(),
                    embedding: EmbeddingVector::Float(p.embeddings.values),
                });
            }
            let tokens = prompt_tokens.min(u32::MAX as u64) as u32;
            let source = if usage_reported {
                EmbeddingUsageSource::Reported
            } else {
                EmbeddingUsageSource::Unavailable
            };
            Ok(EmbeddingResponse {
                object: "list".to_string(),
                model: model_echo,
                data,
                usage: EmbeddingUsage {
                    prompt_tokens: tokens,
                    total_tokens: tokens,
                    // The upstream reports no total; the one above is the
                    // prompt count, filled for the client.
                    upstream_total_tokens: 0,
                    source,
                },
            })
        })
        .await
    }
}

/// `:predict` response for text-embedding models, per
/// <https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings>.
#[derive(Debug, Deserialize)]
struct VertexPredictEmbeddingsResponse {
    #[serde(default)]
    predictions: Vec<VertexEmbeddingPrediction>,
}

#[derive(Debug, Deserialize)]
struct VertexEmbeddingPrediction {
    embeddings: VertexEmbeddingsPayload,
}

#[derive(Debug, Deserialize)]
struct VertexEmbeddingsPayload {
    values: Vec<f32>,
    #[serde(default)]
    statistics: Option<VertexEmbeddingStatistics>,
}

#[derive(Debug, Deserialize)]
struct VertexEmbeddingStatistics {
    token_count: Option<u64>,
}

impl VertexBridge {
    /// Dispatch Gemini chat (publisher `google`). URL +
    /// body shape per
    /// <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/gemini>.
    async fn chat_gemini(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatResponse, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        // Validate all URL-path tokens to keep operator-supplied
        // strings from injecting path segments / query params.
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        validate_url_token("upstream_id", upstream_id)?;

        let url = aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/gemini-generate",
            upstream_id,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || {
                let base =
                    self.resolve_api_base(&creds.region, ctx.provider_key.api_base.as_deref())?;
                Ok::<_, BridgeError>(format!(
                    "{base}/v1/projects/{project}/locations/{region}/publishers/google/models/{model}:generateContent",
                    project = creds.project,
                    region = creds.region,
                    model = upstream_id,
                ))
            },
        )?;

        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, gemini_needs_fetch).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let shared_request_type = gemini_shared_request_type(&req)?;
        let body = {
            let typed = build_gemini_request_with(&req, upstream_id, &fetched)?;
            // Serialize to JSON, then apply the per-ProviderKey override
            // pipeline (#339). The Gemini `contents` shape does not match the
            // OpenAI-style top-level keys the request transforms target, so
            // renames/clamps are usually no-ops here — but default_body_fields
            // / default_headers still apply.
            let mut body = serde_json::to_value(&typed)
                .map_err(|e| BridgeError::Config(format!("serialize Gemini request body: {e}")))?;
            drop(typed);
            apply_body_overrides(&mut body, ctx);
            outbound_bytes(&body)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        // Resolve bearer: pre-minted token verbatim, or mint+cache
        // via the in-process token minter from SA JSON. Failure
        // surfaces as a Config error (operator-actionable).
        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let mut headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        with_shared_request_type(&mut headers, shared_request_type);
        let client = self.client_for(ctx);
        let started = Instant::now();

        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aibp_gateway::send_error)?;

            aibp_gateway::note_upstream_response(resp.headers());
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }
            let header_tier = aibp_gateway::chat::gemini_header_service_tier(resp.headers());
            let parsed: GeminiGenerateContentResponse = resp
                .json()
                .await
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
            Ok(gemini_response_into_chat_response(parsed, upstream_id)
                .with_fallback_service_tier(header_tier))
        })
        .await
    }

    /// Dispatch Claude chat (publisher `anthropic`) on Vertex.
    ///
    /// URL: `<base>/v1/projects/<project>/locations/<region>/
    ///       publishers/anthropic/models/<model>:rawPredict`
    ///
    /// Unlike Gemini, Claude on Vertex speaks the **Anthropic Messages**
    /// wire — so the request body is the shared Anthropic Messages JSON
    /// (the same serializer the Bedrock `/invoke` path uses) with two
    /// Vertex-specific shaping steps per Google's Vertex AI Claude
    /// reference
    /// <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/use-claude>
    /// and the Anthropic Vertex SDK
    /// <https://docs.anthropic.com/en/api/claude-on-vertex-ai>:
    ///
    ///   1. Strip `model` — Vertex keys the model off the URL path.
    ///   2. Strip `stream` — `:rawPredict` is the non-stream route.
    ///   3. Add `anthropic_version: "vertex-2023-10-16"` (required).
    ///
    /// Auth is the same GCP OAuth2 Bearer the Gemini path uses (minted
    /// from the SA JSON or supplied pre-minted). The response is the
    /// native Anthropic Messages envelope, decoded by the shared
    /// `response_into_chat_response`; the customer-facing alias restore
    /// happens at the proxy render layer, not here.
    async fn chat_anthropic(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatResponse, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        validate_url_token("upstream_id", upstream_id)?;

        let url = aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/anthropic-rawpredict",
            upstream_id,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || {
                let base =
                    self.resolve_api_base(&creds.region, ctx.provider_key.api_base.as_deref())?;
                Ok::<_, BridgeError>(format!(
                    "{base}/v1/projects/{project}/locations/{region}/publishers/anthropic/models/{model}:rawPredict",
                    project = creds.project,
                    region = creds.region,
                    model = upstream_id,
                ))
            },
        )?;

        // Build the Anthropic Messages body via the shared serializer,
        // then shape it for Vertex (strip model + stream, add the
        // Vertex `anthropic_version`). Mirrors the Bedrock `/invoke`
        // body shaping, differing only in the version string.
        let synthetic_json_tool = matches!(
            structured_output_for(&req, upstream_id),
            StructuredOutput::Tool(_)
        );
        let urls = MediaUrls::Refused("Claude on Vertex AI");
        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, |m| {
            anthropic_needs_fetch(m, urls)
        })
        .await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let body_value = {
            let (system, messages) = split_system_with(&req, urls, &fetched)
                .map_err(|e| BridgeError::InvalidRequest(format!("{e}")))?;
            let mut anthropic_req =
                build_anthropic_request(&req, upstream_id, system, messages, false)?;
            apply_auto_prompt_caching(&mut anthropic_req, &ctx.model);
            let mut body_value = serde_json::to_value(&anthropic_req).map_err(|e| {
                BridgeError::Config(format!("serialize Anthropic request body: {e}"))
            })?;
            drop(anthropic_req);
            // Vertex AI refuses the `scope` a marker may carry on the
            // Anthropic API.
            retain_cache_control_fields(&mut body_value, |k| k != "scope");
            // Apply the per-ProviderKey override pipeline (#339) before the
            // Vertex-specific shaping below, so the `model`/`stream` strip keeps
            // the final say and an override can never reintroduce a URL-borne
            // `model` into the `:rawPredict` body.
            apply_body_overrides(&mut body_value, ctx);
            if let Some(obj) = body_value.as_object_mut() {
                obj.remove("model");
                obj.remove("stream");
                obj.insert(
                    "anthropic_version".to_string(),
                    serde_json::Value::String(VERTEX_ANTHROPIC_VERSION.to_string()),
                );
            }
            outbound_bytes(&body_value)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);

        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let mut headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        retain_vertex_betas(&mut headers)?;
        let client = self.client_for(ctx);
        let started = Instant::now();

        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(body_value)
                .send()
                .await
                .map_err(aibp_gateway::send_error)?;

            aibp_gateway::note_upstream_response(resp.headers());
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }
            let parsed: AnthropicResponse =
                aibp_provider_anthropic::wire::decode_success_body(resp).await?;
            let mut chat = response_into_chat_response(parsed);
            if synthetic_json_tool {
                unwrap_json_tool_call(&mut chat);
            }
            Ok(chat)
        })
        .await
    }

    /// Streaming counterpart of [`Self::chat_anthropic`]. Claude on
    /// Vertex streams via the `:streamRawPredict` action with the SAME
    /// Anthropic Messages body shaping as the non-stream path EXCEPT
    /// `stream: true` is KEPT in the body. The URL action alone does not
    /// signal streaming: the Anthropic Vertex SDK pops `model` into the
    /// URL but *reads* (not removes) `stream`, so `"stream": true` still
    /// rides in the body
    /// <https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/lib/vertex/_client.py>.
    ///
    /// The response is native Anthropic SSE (`message_start` /
    /// `content_block_delta` / `message_delta` / `message_stop`), decoded
    /// by the shared [`AnthropicStreamEvent`] + [`StreamState`] — the
    /// exact decoder the direct Anthropic bridge drives, so streaming
    /// behaviour matches direct Anthropic. Auth + the customer-facing
    /// alias restore are identical to the non-stream path.
    async fn chat_anthropic_stream(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatChunkStream, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        validate_url_token("upstream_id", upstream_id)?;

        let url = aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/anthropic-stream-rawpredict",
            upstream_id,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || {
                let base =
                    self.resolve_api_base(&creds.region, ctx.provider_key.api_base.as_deref())?;
                Ok::<_, BridgeError>(format!(
                    "{base}/v1/projects/{project}/locations/{region}/publishers/anthropic/models/{model}:streamRawPredict",
                    project = creds.project,
                    region = creds.region,
                    model = upstream_id,
                ))
            },
        )?;

        // Same Anthropic Messages body as the non-stream path, but built
        // with stream=true and — unlike `:rawPredict` — `stream` is KEPT
        // in the body (only `model` is stripped into the URL). Add the
        // Vertex `anthropic_version`.
        let urls = MediaUrls::Refused("Claude on Vertex AI");
        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, |m| {
            anthropic_needs_fetch(m, urls)
        })
        .await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let body_value = {
            let (system, messages) = split_system_with(&req, urls, &fetched)
                .map_err(|e| BridgeError::InvalidRequest(format!("{e}")))?;
            let mut anthropic_req =
                build_anthropic_request(&req, upstream_id, system, messages, true)?;
            apply_auto_prompt_caching(&mut anthropic_req, &ctx.model);
            let mut body_value = serde_json::to_value(&anthropic_req).map_err(|e| {
                BridgeError::Config(format!("serialize Anthropic request body: {e}"))
            })?;
            drop(anthropic_req);
            // Vertex AI refuses the `scope` a marker may carry on the
            // Anthropic API.
            retain_cache_control_fields(&mut body_value, |k| k != "scope");
            // Apply the per-ProviderKey override pipeline (#339) before the
            // Vertex-specific shaping below (see the non-stream path). Here
            // `stream` is intentionally KEPT in the body.
            apply_body_overrides(&mut body_value, ctx);
            if let Some(obj) = body_value.as_object_mut() {
                obj.remove("model");
                obj.insert(
                    "anthropic_version".to_string(),
                    serde_json::Value::String(VERTEX_ANTHROPIC_VERSION.to_string()),
                );
            }
            outbound_bytes(&body_value)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);

        // Resolve bearer BEFORE entering the stream future so a
        // token-mint error surfaces as a direct Err, not mid-stream.
        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let mut headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        retain_vertex_betas(&mut headers)?;
        let client = self.client_for(ctx);
        let started = Instant::now();

        let resp = with_deadline(ctx.deadline, started, async move {
            url.post_on(&client)
                .headers(headers)
                .body(body_value)
                .send()
                .await
                .map_err(aibp_gateway::send_error)
        })
        .await?;

        aibp_gateway::note_upstream_response(resp.headers());
        let status = resp.status();
        if !status.is_success() {
            return Err(map_http_error(status, resp).await);
        }

        // Native Anthropic SSE → ChatChunk, driven by the shared
        // StreamState. Mirrors aibp-provider-anthropic's
        // `build_chunk_stream`: parse each `data:` payload into an
        // AnthropicStreamEvent, update rolling state (id/model carried
        // from `message_start`), emit any chunk, and stop on the
        // terminal `message_stop`. Anthropic emits no `[DONE]` sentinel.
        let byte_stream = resp.bytes_stream();
        let stream = async_stream::try_stream! {
            let mut decoder = SseDecoder::new();
            let mut state = StreamState::default();
            let mut byte_stream = Box::pin(byte_stream);

            loop {
                // At EOF, `finish` flushes a last frame the upstream never
                // terminated, and reports a frame that outgrew the bound
                // after the last events were returned.
                let (events, eof) = match byte_stream.next().await {
                    Some(item) => {
                        let bytes: Bytes = item.map_err(|e| BridgeError::Transport(aibp_gateway::transport_error_message(&e)))?;
                        (decoder.feed(bytes.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?, false)
                    }
                    None => (
                        decoder.finish().map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?.into_iter().collect(),
                        true,
                    ),
                };
                for event in events {
                    let SseEvent::Data(data) = event else { continue };
                    let parsed: AnthropicStreamEvent =
                        serde_json::from_str(&data).map_err(|e| {
                            BridgeError::UpstreamDecode(format!(
                                "vertex anthropic stream chunk parse: {e}"
                            ))
                        })?;
                    if let AnthropicStreamEvent::Error { error } = &parsed {
                        Err(aibp_provider_anthropic::wire::stream_error_into_bridge_error(error))?;
                    }
                    if let Some(chunk) = state.next_chunk(&parsed) {
                        yield chunk;
                    }
                    if StreamState::is_terminal(&parsed) {
                        return;
                    }
                }
                if eof {
                    break;
                }
            }
        };

        Ok(Box::pin(stream))
    }

    /// Build the OpenAI-shim chat-completions URL for the MaaS family.
    /// Unlike the Gemini / Anthropic `publishers/<vendor>/...` paths,
    /// the shim has NO publisher segment and NO model in the path — the
    /// model rides in the request body. Only `project` + `region` are
    /// URL-path tokens (validated by the caller).
    fn openai_shim_url(
        &self,
        creds: &VertexSecret,
        api_base: Option<&str>,
    ) -> Result<String, BridgeError> {
        let base = self.resolve_api_base(&creds.region, api_base)?;
        Ok(format!(
            "{base}/v1/projects/{project}/locations/{region}/endpoints/openapi/chat/completions",
            project = creds.project,
            region = creds.region,
        ))
    }

    /// Dispatch Llama + the OpenAI-compatible MaaS family (DeepSeek /
    /// Qwen / gpt-oss / MiniMax / Moonshot / Z.ai) non-stream chat via
    /// Vertex's OpenAI chat-completions shim. Body + response are the
    /// OpenAI wire, reused verbatim from the OpenAI bridge's serializer
    /// / decoder, so behaviour matches direct OpenAI. The model id is
    /// kept in the body's `model` field (the shim keys off it, not the
    /// URL). Reference impl confirms the shim endpoint + OpenAI body:
    /// <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/llama#openai>.
    async fn chat_openai_shim(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatResponse, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        // Only project + region are URL-path tokens; the model id rides
        // in the body and may legitimately contain `/` (e.g.
        // `meta/llama-3.3-70b-instruct-maas`), so it is NOT validated as
        // a URL token here.
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;

        let url = aibp_gateway::url_cache::cached_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/openai-shim",
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || self.openai_shim_url(&creds, ctx.provider_key.api_base.as_deref()),
        )?;

        let body = {
            let messages = openai_messages_from(&req, DeveloperRoleMode::MapToSystem);
            let typed = build_openai_request(&req, upstream_id, &messages, false);
            let mut body = serde_json::to_value(&typed).map_err(|e| {
                BridgeError::Config(format!("serialize OpenAI shim request body: {e}"))
            })?;
            // Apply the per-ProviderKey override pipeline (#339). The shim
            // speaks the OpenAI wire, so renames / clamps / default fields all
            // apply directly; the model id is kept in the body.
            apply_body_overrides(&mut body, ctx);
            outbound_bytes(&body)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);

        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let started = Instant::now();

        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aibp_gateway::send_error)?;
            aibp_gateway::note_upstream_response(resp.headers());
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }
            let header_tier = aibp_gateway::chat::gemini_header_service_tier(resp.headers());
            let parsed: OpenAiResponse =
                aibp_gateway::decode_success_body(resp, aibp_gateway::UpstreamWire::Vertex)
                    .await?;
            Ok(openai_response_into_chat_response(parsed).with_fallback_service_tier(header_tier))
        })
        .await
    }

    /// Streaming counterpart of [`Self::chat_openai_shim`]. The shim
    /// emits OpenAI-style SSE (`data: {chunk}` lines terminated by
    /// `data: [DONE]`), so reuse the shared [`SseDecoder`] + the OpenAI
    /// stream-chunk decoder. `stream: true` goes in the body (the shim
    /// has no `?alt=sse`-style query).
    async fn chat_openai_shim_stream(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatChunkStream, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;

        let url = aibp_gateway::url_cache::cached_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/openai-shim",
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || self.openai_shim_url(&creds, ctx.provider_key.api_base.as_deref()),
        )?;

        let body = {
            let messages = openai_messages_from(&req, DeveloperRoleMode::MapToSystem);
            let typed = build_openai_request(&req, upstream_id, &messages, true);
            let mut body = serde_json::to_value(&typed).map_err(|e| {
                BridgeError::Config(format!("serialize OpenAI shim request body: {e}"))
            })?;
            // Apply the per-ProviderKey override pipeline (#339); `stream: true`
            // stays in the body.
            apply_body_overrides(&mut body, ctx);
            outbound_bytes(&body)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);

        // Resolve bearer BEFORE entering the stream future so a
        // token-mint error surfaces as a direct Err, not mid-stream.
        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let started = Instant::now();

        let resp = with_deadline(ctx.deadline, started, async move {
            url.post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aibp_gateway::send_error)
        })
        .await?;

        aibp_gateway::note_upstream_response(resp.headers());
        let status = resp.status();
        if !status.is_success() {
            return Err(map_http_error(status, resp).await);
        }

        let header_tier = aibp_gateway::chat::gemini_header_service_tier(resp.headers());
        let byte_stream = resp.bytes_stream();
        let stream = async_stream::try_stream! {
            let mut decoder = SseDecoder::new();
            let mut tool_call_indexer = ToolCallIndexer::default();
            let mut byte_stream = Box::pin(byte_stream);

            while let Some(item) = byte_stream.next().await {
                let bytes: Bytes = item.map_err(|e| BridgeError::Transport(aibp_gateway::transport_error_message(&e)))?;
                for event in decoder.feed(bytes.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
                    match event {
                        SseEvent::Data(data) => {
                            let parsed = parse_vertex_openai_stream_payload(
                                &data,
                                "vertex openai-shim stream chunk parse",
                            )?;
                            for chunk in openai_stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer) {
                                yield chunk.with_fallback_service_tier(&header_tier);
                            }
                        }
                        // OpenAI shim terminates with `data: [DONE]`;
                        // stop emitting on the sentinel.
                        SseEvent::Done => {}
                    }
                }
            }
            // Flush a partial trailing chunk if the connection drops
            // without a final blank line.
            if let Some(SseEvent::Data(data)) = decoder
                .finish()
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?
            {
                let parsed = parse_vertex_openai_stream_payload(
                    &data,
                    "vertex openai-shim stream tail parse",
                )?;
                for chunk in openai_stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer) {
                    yield chunk.with_fallback_service_tier(&header_tier);
                }
            }
        };

        Ok(Box::pin(stream))
    }

    /// Build the `:rawPredict` / `:streamRawPredict` URL for the Mistral
    /// (`publishers/mistralai`) and AI21 (`publishers/ai21`) partner rail.
    /// UNLIKE the OpenAI shim (`endpoints/openapi/chat/completions`, no
    /// model in the URL), these partners use a
    /// `publishers/<vendor>/models/<model>:<action>` URL AND keep the
    /// model in the OpenAI body — the model id appears in BOTH. `segment`
    /// is `publisher.url_segment()` (`publishers/mistralai` |
    /// `publishers/ai21`); `action` is `rawPredict` | `streamRawPredict`.
    fn partner_rawpredict_url(
        &self,
        creds: &VertexSecret,
        api_base: Option<&str>,
        segment: &str,
        model: &str,
        action: &str,
    ) -> Result<String, BridgeError> {
        let base = self.resolve_api_base(&creds.region, api_base)?;
        Ok(format!(
            "{base}/v1/projects/{project}/locations/{region}/{segment}/models/{model}:{action}",
            project = creds.project,
            region = creds.region,
        ))
    }

    /// Dispatch Mistral (`mistral-*` / `codestral-*`) and AI21 Jamba
    /// (`jamba-*`) non-stream chat. Both speak an OpenAI-compatible body
    /// over the partner `:rawPredict` URL — so reuse the OpenAI bridge's
    /// serializer + response decoder verbatim. UNLIKE the OpenAI shim, the
    /// model id is a URL path segment here (and is ALSO kept in the body),
    /// so validate it as a URL token. Wire confirmed against the Vertex
    /// Mistral docs
    /// <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/mistral>
    /// and Google's Vertex AI21 sample (GoogleCloudPlatform/vertex-ai-samples
    /// `ai21labs_intro.ipynb`): a `{model, messages, max_tokens, stream}`
    /// body POSTed to `publishers/{mistralai|ai21}/models/<model>:rawPredict`.
    async fn chat_mistral_ai21(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
        publisher: VertexPublisher,
    ) -> Result<ChatResponse, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        // The model id is a URL path segment here (Mistral / AI21 ids are
        // clean — no `/`, no `@` — so this never rejects a valid id).
        validate_url_token("upstream_id", upstream_id)?;

        let segment = publisher.url_segment().ok_or_else(|| {
            BridgeError::Config(format!(
                "vertex publisher {publisher:?} has no URL segment for the :rawPredict rail"
            ))
        })?;
        let url = aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/partner-rawpredict",
            upstream_id,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
                segment,
            ],
            || {
                self.partner_rawpredict_url(
                    &creds,
                    ctx.provider_key.api_base.as_deref(),
                    segment,
                    upstream_id,
                    "rawPredict",
                )
            },
        )?;

        // OpenAI chat-completions body — same serializer the OpenAI-shim
        // (Llama/MaaS) rail uses. The model is KEPT in the body (Mistral /
        // AI21 on Vertex expect it in both the URL and the body).
        let body = {
            let messages = openai_messages_from(&req, DeveloperRoleMode::MapToSystem);
            let typed = build_openai_request(&req, upstream_id, &messages, false);
            let mut body = serde_json::to_value(&typed)
                .map_err(|e| BridgeError::Config(format!("serialize OpenAI request body: {e}")))?;
            // Apply the per-ProviderKey override pipeline (#339). The model id
            // is kept in the body (Mistral / AI21 expect it in both URL + body).
            apply_body_overrides(&mut body, ctx);
            outbound_bytes(&body)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);

        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let started = Instant::now();

        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aibp_gateway::send_error)?;
            aibp_gateway::note_upstream_response(resp.headers());
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }
            let header_tier = aibp_gateway::chat::gemini_header_service_tier(resp.headers());
            let parsed: OpenAiResponse =
                aibp_gateway::decode_success_body(resp, aibp_gateway::UpstreamWire::Vertex)
                    .await?;
            Ok(openai_response_into_chat_response(parsed).with_fallback_service_tier(header_tier))
        })
        .await
    }

    /// Streaming counterpart of [`Self::chat_mistral_ai21`]. Same OpenAI
    /// body + decoders as the non-stream path, but the `:streamRawPredict`
    /// action and `stream: true` kept in the body; the response is OpenAI
    /// SSE (`data: {chunk}` terminated by `data: [DONE]`), decoded by the
    /// shared [`SseDecoder`] + the OpenAI stream-chunk decoder.
    async fn chat_mistral_ai21_stream(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
        publisher: VertexPublisher,
    ) -> Result<ChatChunkStream, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        validate_url_token("upstream_id", upstream_id)?;

        let segment = publisher.url_segment().ok_or_else(|| {
            BridgeError::Config(format!(
                "vertex publisher {publisher:?} has no URL segment for the :streamRawPredict rail"
            ))
        })?;
        let url = aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/partner-stream-rawpredict",
            upstream_id,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
                segment,
            ],
            || {
                self.partner_rawpredict_url(
                    &creds,
                    ctx.provider_key.api_base.as_deref(),
                    segment,
                    upstream_id,
                    "streamRawPredict",
                )
            },
        )?;

        let body = {
            let messages = openai_messages_from(&req, DeveloperRoleMode::MapToSystem);
            let typed = build_openai_request(&req, upstream_id, &messages, true);
            let mut body = serde_json::to_value(&typed)
                .map_err(|e| BridgeError::Config(format!("serialize OpenAI request body: {e}")))?;
            // Apply the per-ProviderKey override pipeline (#339); `stream: true`
            // stays in the body (model id rides in both URL + body).
            apply_body_overrides(&mut body, ctx);
            outbound_bytes(&body)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);

        // Resolve bearer BEFORE entering the stream future so a
        // token-mint error surfaces as a direct Err, not mid-stream.
        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let started = Instant::now();

        let resp = with_deadline(ctx.deadline, started, async move {
            url.post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aibp_gateway::send_error)
        })
        .await?;

        aibp_gateway::note_upstream_response(resp.headers());
        let status = resp.status();
        if !status.is_success() {
            return Err(map_http_error(status, resp).await);
        }

        let header_tier = aibp_gateway::chat::gemini_header_service_tier(resp.headers());
        let byte_stream = resp.bytes_stream();
        let stream = async_stream::try_stream! {
            let mut decoder = SseDecoder::new();
            let mut tool_call_indexer = ToolCallIndexer::default();
            let mut byte_stream = Box::pin(byte_stream);

            while let Some(item) = byte_stream.next().await {
                let bytes: Bytes = item.map_err(|e| BridgeError::Transport(aibp_gateway::transport_error_message(&e)))?;
                for event in decoder.feed(bytes.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
                    match event {
                        SseEvent::Data(data) => {
                            let parsed = parse_vertex_openai_stream_payload(
                                &data,
                                "vertex partner :streamRawPredict chunk parse",
                            )?;
                            for chunk in openai_stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer) {
                                yield chunk.with_fallback_service_tier(&header_tier);
                            }
                        }
                        // OpenAI-compatible upstreams (Mistral / AI21)
                        // terminate with `data: [DONE]`; stop on the sentinel.
                        SseEvent::Done => {}
                    }
                }
            }
            if let Some(SseEvent::Data(data)) = decoder
                .finish()
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?
            {
                let parsed = parse_vertex_openai_stream_payload(
                    &data,
                    "vertex partner :streamRawPredict tail parse",
                )?;
                for chunk in openai_stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer) {
                    yield chunk.with_fallback_service_tier(&header_tier);
                }
            }
        };

        Ok(Box::pin(stream))
    }

    /// Dispatch Gemini streaming chat (publisher `google`).
    ///
    /// URL: `<base>/v1/projects/<project>/locations/<region>/
    ///       publishers/google/models/<model>:streamGenerateContent?alt=sse`
    ///
    /// Per the official Vertex AI REST docs
    /// <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference#stream>,
    /// the `?alt=sse` query selects the SSE wire (`data: {json}\n\n`
    /// chunks). Without it the same path emits a JSON array stream
    /// (one JSON object per chunk, comma-separated) — not implemented
    /// here because every DP-side consumer wants SSE.
    ///
    /// Unlike OpenAI, Gemini does NOT emit a `data: [DONE]` sentinel
    /// — the upstream simply closes the connection after the last
    /// chunk (typically the one carrying `finishReason` and
    /// `usageMetadata`). The decoder treats either pattern as end of
    /// stream so a future upstream change that adds `[DONE]` doesn't
    /// break us.
    async fn chat_gemini_stream(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatChunkStream, BridgeError> {
        let creds = VertexSecret::parse(&ctx.provider_key.api_key)?;
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        validate_url_token("upstream_id", upstream_id)?;

        let url = aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            "vertex/gemini-stream-generate",
            upstream_id,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || {
                let base =
                    self.resolve_api_base(&creds.region, ctx.provider_key.api_base.as_deref())?;
                Ok::<_, BridgeError>(format!(
                    "{base}/v1/projects/{project}/locations/{region}/publishers/google/models/{model}:streamGenerateContent?alt=sse",
                    project = creds.project,
                    region = creds.region,
                    model = upstream_id,
                ))
            },
        )?;

        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, gemini_needs_fetch).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let shared_request_type = gemini_shared_request_type(&req)?;
        let body = {
            let typed = build_gemini_request_with(&req, upstream_id, &fetched)?;
            // Serialize + apply the per-ProviderKey override pipeline (#339)
            // before sending (see the non-stream path for the rail caveat).
            let mut body = serde_json::to_value(&typed)
                .map_err(|e| BridgeError::Config(format!("serialize Gemini request body: {e}")))?;
            drop(typed);
            apply_body_overrides(&mut body, ctx);
            outbound_bytes(&body)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        // Resolve bearer (pre-minted OR minted-from-SA) BEFORE
        // entering the stream future so token-mint errors surface
        // as a direct Err return rather than being yielded mid-stream.
        let access_token = creds.resolve_access_token(&self.token_minter).await?;
        let mut headers = build_request_headers(&access_token, &ctx.request_id, &ctx.header_ctx())?;
        with_shared_request_type(&mut headers, shared_request_type);
        let client = self.client_for(ctx);
        let started = Instant::now();

        let resp = with_deadline(ctx.deadline, started, async move {
            url.post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aibp_gateway::send_error)
        })
        .await?;

        aibp_gateway::note_upstream_response(resp.headers());
        let status = resp.status();
        if !status.is_success() {
            return Err(map_http_error(status, resp).await);
        }

        let upstream_id_owned = upstream_id.to_string();
        let header_tier = aibp_gateway::chat::gemini_header_service_tier(resp.headers());
        let byte_stream = resp.bytes_stream();

        // try_stream! adapts the byte stream into a Stream of
        // Result<ChatChunk, BridgeError>. Pattern mirrors the
        // openai bridge's chat_stream — see
        // `aibp-provider-openai::build_chunk_stream`.
        let stream = async_stream::try_stream! {
            let mut decoder = SseDecoder::new();
            // The header is the fallback; a body tier replaces it.
            let mut state = GeminiStreamState {
                service_tier: header_tier,
                ..Default::default()
            };
            let mut byte_stream = Box::pin(byte_stream);

            while let Some(item) = byte_stream.next().await {
                let bytes: Bytes = item.map_err(|e| BridgeError::Transport(aibp_gateway::transport_error_message(&e)))?;
                for event in decoder.feed(bytes.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
                    if let SseEvent::Data(data) = event {
                        let parsed = parse_vertex_gemini_stream_payload(
                            &data,
                            "vertex stream chunk parse",
                        )?;
                        for chunk in
                            gemini_chunk_into_chat_chunks(parsed, &upstream_id_owned, &mut state)
                        {
                            yield chunk;
                        }
                    }
                    // SseEvent::Done would fire only if upstream emits
                    // [DONE]; Gemini doesn't. We tolerate either pattern
                    // by simply ignoring the sentinel — the stream-close
                    // signal is the byte stream ending.
                }
            }
            // Flush any buffered trailing bytes — Gemini closes
            // cleanly so this rarely fires, but it covers a partial
            // last chunk if the upstream connection drops without a
            // final `\n\n`.
            if let Some(SseEvent::Data(data)) = decoder
                .finish()
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?
            {
                let parsed = parse_vertex_gemini_stream_payload(
                    &data,
                    "vertex stream tail parse",
                )?;
                for chunk in
                    gemini_chunk_into_chat_chunks(parsed, &upstream_id_owned, &mut state)
                {
                    yield chunk;
                }
            }
        };

        Ok(Box::pin(stream))
    }
}

/// What one Gemini stream remembers across its chunks.
#[derive(Default)]
struct GeminiStreamState {
    /// Per choice: the assistant role chunk has gone out, and the tool
    /// calls emitted so far — the next call's `index`.
    choices: std::collections::BTreeMap<u32, GeminiStreamChoice>,
    /// The last tier the stream reported, stamped on every chunk.
    service_tier: Option<ServiceTier>,
}

#[derive(Default)]
struct GeminiStreamChoice {
    emitted_role: bool,
    tool_calls: usize,
}

impl GeminiStreamState {
    fn choice(&mut self, index: u32) -> &mut GeminiStreamChoice {
        self.choices.entry(index).or_default()
    }
}

/// Translate one Gemini stream chunk into the gateway's
/// [`ChatChunk`] sequence. Every candidate (`n > 1` streams several per
/// frame, keyed by `index`) yields up to TWO chunks for its choice:
///
/// 1. **Role chunk** (only on the choice's first emission carrying text
///    or a tool call) — sets `delta.role = Role::Assistant` so downstream
///    consumers know this is an assistant turn. Mirrors OpenAI's
///    "first-chunk-is-role" wire convention.
/// 2. **Content / terminal chunk** — carries the text delta, its
///    `logprobs`, any `functionCall` parts as complete `tool_calls` deltas
///    (Gemini streams each call whole, never split across chunks; each gets
///    the next `index` of its choice), and, on the final upstream chunk, the
///    `finish_reason` populated from `finishReason`.
///
/// The frame's usage rides its last chunk. A frame with no candidate
/// still reports its usage, and a blocked prompt — feedback and no
/// candidate — finishes choice 0 as `content_filter`.
fn gemini_chunk_into_chat_chunks(
    mut raw: GeminiGenerateContentResponse,
    upstream_id: &str,
    state: &mut GeminiStreamState,
) -> Vec<ChatChunk> {
    // Vertex stamps `usageMetadata` on every frame but fills the counters
    // only on the last; the earlier ones carry `trafficType` alone. Such a
    // frame is not a usage report: read as one, its missing
    // `totalTokenCount` would make the whole stream's total unreported.
    if let Some(tier) = raw
        .usage_metadata
        .as_ref()
        .and_then(GeminiUsageMetadata::service_tier)
    {
        state.service_tier = Some(tier);
    }
    let blocked = raw.prompt_blocked();
    let candidates = raw.indexed_candidates();
    let mut usage = raw
        .usage_metadata
        .filter(GeminiUsageMetadata::reports_counts)
        .map(GeminiUsageMetadata::into_usage_stats);

    let chunk = |choice_index: u32, delta: ChatDelta, state: &GeminiStreamState| ChatChunk {
        choice_index,
        logprobs: None,
        id: String::new(),
        model: upstream_id.to_string(),
        delta,
        finish_reason: None,
        usage: None,
        service_tier: state.service_tier.clone(),
        accounting_usage: None,
    };
    let role = || ChatDelta {
        role: Some(Role::Assistant),
        ..Default::default()
    };

    let mut chunks = Vec::with_capacity(2 * candidates.len().max(1));
    if candidates.is_empty() && (blocked || usage.is_some()) {
        let mut terminal = chunk(0, ChatDelta::default(), state);
        if blocked {
            let choice = state.choice(0);
            if !choice.emitted_role {
                choice.emitted_role = true;
                terminal.delta = role();
            }
            terminal.finish_reason = Some(FinishReason::ContentFilter);
        }
        terminal.usage = usage.take();
        chunks.push(terminal);
        return chunks;
    }
    for (index, c) in candidates {
        let logprobs = gemini_logprobs(c.logprobs_result.as_ref());
        let (text, tool_calls) = c.content.map(gemini_parts_into_message).unwrap_or_default();
        // Distinguish "no finishReason field" from "finishReason: STOP".
        // The non-stream path collapses both to FinishReason::Stop (since
        // ChatResponse always carries a finish_reason); on the stream
        // path we only attach finish_reason when upstream explicitly set
        // one, otherwise downstream consumers assume "stream still going".
        //
        // Gemini ends a tool-calling turn with `STOP`, often on a later
        // chunk than the calls; a choice that called tools finishes as
        // `tool_calls`, like the non-stream response.
        let choice = state.choice(index);
        let finish_reason = c.finish_reason.as_deref().map(|s| {
            if !tool_calls.is_empty() || choice.tool_calls > 0 {
                finish_with_tool_calls(Some(s))
            } else {
                map_gemini_finish_reason(Some(s))
            }
        });
        let emit_role = !choice.emitted_role && (!text.is_empty() || !tool_calls.is_empty());
        if emit_role {
            choice.emitted_role = true;
        }
        let tool_calls: Vec<serde_json::Value> = tool_calls
            .into_iter()
            .map(|mut call| {
                call["index"] = choice.tool_calls.into();
                choice.tool_calls += 1;
                call
            })
            .collect();
        if emit_role {
            chunks.push(chunk(index, role(), state));
