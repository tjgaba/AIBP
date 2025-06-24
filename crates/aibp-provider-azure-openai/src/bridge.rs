//! `AzureOpenAiBridge` — family Bridge for [`Adapter::AzureOpenai`].
//!
//! Wire shape is OpenAI chat-completions (parsers reused from
//! `aibp-provider-openai::wire`). Azure differs on three axes:
//!
//! 1. **URL pattern** — deployment-keyed:
//!    `https://<resource>.openai.azure.com/openai/deployments/<deployment>/chat/completions?api-version=<version>`
//! 2. **Auth header** — `api-key: <secret>` (NOT `Authorization: Bearer`)
//! 3. **Response extension** — Azure adds `prompt_filter_results` /
//!    `content_filter_results` blocks; the reused OpenAI parsers
//!    tolerate them via serde's default-deny-on-known behavior.
//!
//! Override apply pipeline (request body + headers) mirrors
//! `OpenAiBridge` and reuses the helpers from
//! `aibp_provider_openai::overrides`.

use aibp_core::{RequestOverrides, ResponseOverrides, StreamDoneMarker};
use aibp_gateway::{
    apply_request_headers, Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream,
    ChatFormat, ChatResponse, SseDecoder, SseEvent, UpstreamHeaderContext,
};
use async_trait::async_trait;
use futures::StreamExt;
use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};
use reqwest::{header, Client, StatusCode};
use serde_json::Value;
use std::time::{Duration, Instant};

use aibp_provider_openai::close_strict_response_format_schema;
use aibp_provider_openai::overrides::{
    apply_content_list_to_string, apply_default_body_fields, apply_param_constraints,
    apply_param_renames, apply_stream_done_marker_policy, extract_reasoning_field,
    StreamDoneOutcome,
};
use aibp_provider_openai::reasoning::{is_reasoning_model, ReasoningFamily};
use aibp_provider_openai::wire::{
    build_request, messages_from, response_into_chat_response, stream_chunk_into_chat_chunks,
    DeveloperRoleMode, OpenAiResponse, OpenAiStreamChunk, ToolCallIndexer,
};

use crate::aad_token_mint::TokenMinter;
use crate::wire;

use std::sync::Arc;

/// The bridge pins Azure API version `2024-10-21`, whose request-message
/// union does not define `developer`. Azure documents developer instructions
/// as functionally equivalent to system instructions, so both chat paths map
/// them to the supported `system` wire role.
const AZURE_DEVELOPER_ROLE_MODE: DeveloperRoleMode = DeveloperRoleMode::MapToSystem;

/// Family Bridge for Azure OpenAI Service.
pub struct AzureOpenAiBridge {
    client: Client,
    /// Static `name()` returned to the Hub. Distinct from `"openai"`
    /// so dashboards can split Azure traffic from canonical OpenAI
    /// traffic in metrics.
    name: &'static str,
    /// In-process AAD token cache + minter. Used only when the
    /// inbound `ProviderKey.api_key` parses to the AAD branch; the
    /// api-key branch bypasses this entirely. `Arc` so the bridge
    /// remains cheaply clonable for callers that share it across
    /// Hub registrations.
    token_minter: Arc<TokenMinter>,
    /// Test-only POST URL override. When set, [`Bridge::chat`] /
    /// [`Bridge::chat_stream`] still run resolve / validation /
    /// header / body building against the real `AzureUpstreamRef`,
    /// but the final HTTP request goes to this URL instead of
    /// `<resource>.openai.azure.com`. Lets wiremock cover the
    /// full bridge entry point (not only the helper sub-fns).
    #[cfg(test)]
    url_override: Option<String>,
}

impl AzureOpenAiBridge {
    /// Construct an Azure OpenAI bridge with the canonical name
    /// `"azure-openai"`. The Hub looks this up via [`Bridge::name`]
    /// when emitting per-request metrics (provider label).
    pub fn new() -> Self {
        Self::with_client(default_client())
    }

    /// Construct an Azure OpenAI bridge with a caller-supplied
    /// [`reqwest::Client`]. Useful when downstream callers want to
    /// share a connection pool with other bridges or pin custom
    /// timeouts. Public surface — not test-only.
    pub fn with_client(client: Client) -> Self {
        Self {
            token_minter: Arc::new(TokenMinter::new(client.clone())),
            client,
            name: "azure-openai",
            #[cfg(test)]
            url_override: None,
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

    /// Test-only seam: replace the AAD token endpoint host on the
    /// internal minter (without touching the chat-completions URL
    /// override on `url_override`). Used by AAD-flow tests so
    /// `client_credentials` POSTs land on a wiremock instance.
    #[cfg(test)]
    pub(crate) fn with_aad_token_endpoint_override(mut self, url: impl Into<String>) -> Self {
        self.token_minter =
            Arc::new(TokenMinter::new(self.client.clone()).with_token_endpoint_override(url));
        self
    }

    /// Resolve the URL the bridge will POST to. Returns
    /// `upstream.chat_completions_url()` in production; tests can
    /// override via [`Self::with_url_override`].
    ///
    /// Cached per (Provider Key, deployment): the URL embeds the
    /// deployment name, so a key fronting several deployments needs a row
    /// each — keying only by Provider Key would make every deployment
    /// invalidate the previous one's row and rebuild on every request.
    /// The fingerprint is the raw `api_base`, the one input
    /// `AzureUpstreamRef::resolve` derives the rest from; the api-version
    /// is a pinned constant.
    fn resolve_url(
        &self,
        ctx: &BridgeContext,
        upstream: &AzureUpstreamRef,
    ) -> aibp_gateway::url_cache::EndpointUrl {
        #[cfg(test)]
        if let Some(u) = &self.url_override {
            // Uncached, and handed over as a raw string so reqwest
            // parses it exactly as it always did: the override exists so
            // wiremock can stand in for a canonical Azure host, and each
            // test server is a different port under one `api_base`.
            return aibp_gateway::url_cache::EndpointUrl::Unparsed(u.clone());
        }
        aibp_gateway::url_cache::cached_model_endpoint_url(
            &ctx.provider_key_id,
            "azure/chat",
            &upstream.deployment,
            &[ctx.provider_key.api_base.as_deref().unwrap_or("")],
            || Ok::<_, std::convert::Infallible>(upstream.chat_completions_url()),
        )
        .unwrap_or_else(|never| match never {})
    }

    /// Test-only seam: rewrite the POST URL so wiremock can stand
    /// in for `<resource>.openai.azure.com`. Header / body / resolve
    /// / validation paths still run normally against the canonical
    /// api_base configured on the ProviderKey.
    #[cfg(test)]
    pub(crate) fn with_url_override(mut self, url: impl Into<String>) -> Self {
        self.url_override = Some(url.into());
        self
    }

    /// Resolve the per-request auth pair from the provider key's
    /// secret. Returns either an `api_key` (verbatim resource-key)
    /// or a `bearer_token` (freshly minted-or-cached AAD access
    /// token). Token-mint failures (e.g. AAD 401 invalid_client)
    /// surface as `Err` here so `chat()` / `chat_stream()` short-
    /// circuit BEFORE attempting the upstream Azure OpenAI call.
    async fn resolve_auth(&self, ctx: &BridgeContext) -> Result<AzureAuth, BridgeError> {
        match AzureSecret::parse(&ctx.provider_key.api_key)? {
            AzureSecret::ApiKey(key) => Ok(AzureAuth {
                api_key: Some(key),
                bearer_token: None,
            }),
            AzureSecret::Aad(creds) => {
                let token = self.token_minter.get_token(&creds).await?;
                Ok(AzureAuth {
                    api_key: None,
                    bearer_token: Some(token),
                })
            }
        }
    }
}

impl Default for AzureOpenAiBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn default_client() -> Client {
    aibp_gateway::client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Parsed Azure upstream reference resolved from a provider_key's
/// `api_base` + the request's upstream model id.
///
/// Azure's chat-completions URL pattern (per
/// <https://learn.microsoft.com/en-us/azure/ai-services/openai/reference>):
///
/// ```text
/// https://<resource>.openai.azure.com/openai/deployments/<deployment>/chat/completions?api-version=<version>
/// ```
///
/// - `resource` — the Azure resource name, e.g. `acme-prod-west-us`
/// - `deployment` — operator-named deployment, e.g. `gpt4o-prod`
/// - `api_version` — Azure's date-stamped API version, e.g. `2024-10-21`
///
/// The resolver is intentionally cautious — any missing piece produces
/// a clear `BridgeError::Config` so an operator can fix the
/// registration before traffic ever hits Azure.
/// **Construction**: marked `#[non_exhaustive]` so future field
/// additions don't break downstream crates. External callers should
/// always go through [`Self::resolve`]; in-crate tests can use
/// `..Default::default()`-style struct-literal completion (no
/// `Default` impl is offered yet, but the `Debug` derive lets test
/// failures dump the full shape).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AzureUpstreamRef {
    pub resource: String,
    pub deployment: String,
    pub api_version: String,
    /// Operator-supplied verbatim upstream base URL, used when
    /// `ProviderKey.api_base` does NOT match the canonical
    /// `<resource>.openai.azure.com` host shape. Set for corporate
    /// proxies, private-VPC endpoints, mock services. When `Some(_)`,
    /// `resource` is empty and `chat_completions_url()` builds the
    /// URL off this override instead of `<resource>.openai.azure.com`.
    ///
    /// Fixes api7/ai-gateway#391 — pre-fix builds rejected any
    /// `api_base` whose host didn't end in `.openai.azure.com`
    /// with a `Config` error, blocking BYO override deployments.
    ///
    /// **Typo caveat**: this override mode accepts any HTTP/HTTPS
    /// URL. A typo like `https://acme.openai.azur.com` (missing
    /// `e`) no longer errors at resolve time — it silently activates
    /// override mode and routes traffic to wherever that domain
    /// resolves. Operators are responsible for double-checking the
    /// URL. Same risk model as the OpenAI / Anthropic / Bedrock
    /// bridges, which already accept arbitrary operator-supplied
    /// `api_base`. The trade-off is intentional: enabling corporate-
    /// proxy / private-VPC / mock deployments requires accepting
    /// arbitrary hosts.
    ///
    /// **Path preservation**: an `api_base` with an internal path
    /// segment (e.g. `https://corp-proxy/azure-passthrough`) is
    /// preserved verbatim. The bridge appends `/openai/deployments/<d>/...`
    /// to whatever the operator supplied, including any internal
    /// prefix.
    pub upstream_override: Option<String>,
}

impl AzureUpstreamRef {
    /// Most recent GA REST API version at crate publish time.
    /// Operators **must** pin an explicit version via
    /// `provider_key.api_base` for production traffic — this constant
    /// is a stop-gap default. Azure deprecates older versions on a
    /// published schedule:
    /// <https://learn.microsoft.com/en-us/azure/ai-services/openai/api-version-deprecation>.
    ///
    /// Pinned at a GA shape (`YYYY-MM-DD`, no `-preview` suffix) so a
    /// future bump can't silently re-introduce a preview default.
    pub const DEFAULT_API_VERSION: &'static str = "2024-10-21";

    /// Resolve from the deployment name + an optional pre-parsed
    /// `api_base`.
    ///
    /// Both `deployment` and the resolved `resource` are validated to
    /// match a strict `[A-Za-z0-9_-]+` shape: Azure resource names
    /// and deployment names are constrained to that set per the
    /// portal, and a URL-injection vector via `?`, `#`, `/`, or
    /// whitespace would let an operator-supplied default redirect
    /// the dispatch to an attacker-pinned API version.
    pub fn resolve(deployment: &str, api_base: Option<&str>) -> Result<Self, BridgeError> {
        validate_url_token("deployment name", deployment)?;

        let base = api_base.unwrap_or_default().trim();
        if base.is_empty() {
            return Err(BridgeError::InvalidUpstreamConfig(
                "azure provider_key has no api_base — \
                 expected https://<resource>.openai.azure.com, a bare resource name, \
                 or a verbatim override URL (https://<host>[:<port>])"
                    .into(),
            ));
        }

        if let Some(rest) = base
            .strip_prefix("https://")
            .or_else(|| base.strip_prefix("http://"))
        {
            // Canonical form: split off the leading host segment
            // before the first `.`. If the remainder of the host is
            // `openai.azure.com` and the segment is a resource name,
            // extract the resource as today. Otherwise (another host, or
            // a URL whose authority carries more than a resource name)
            // fall through to the verbatim-override path.
            if let Some((host_resource, host_tail)) = rest.split_once('.') {
                let host_tail_trimmed = host_tail.trim_end_matches('/');
                let host_tail_core = host_tail_trimmed
                    .split_once('/')
                    .map(|(host, _path)| host)
                    .unwrap_or(host_tail_trimmed);
                if host_tail_core == "openai.azure.com"
                    && validate_url_token("resource name", host_resource).is_ok()
                {
                    return Ok(Self {
                        resource: host_resource.to_string(),
                        deployment: deployment.to_string(),
                        api_version: Self::DEFAULT_API_VERSION.to_string(),
                        upstream_override: None,
                    });
                }
            }

            // Verbatim-override branch — corporate proxy / private
            // endpoint / mock service. Defence-in-depth checks mirror
            // the Vertex sibling fix (#390): query and fragment are
            // refused, because each opens an injection / api-version-
            // downgrade vector. Scheme is
            // already constrained to `http://` or `https://` by the outer
            // `strip_prefix` chain.
            if base.contains('?') {
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "azure api_base {base:?} must not contain a query string \
                     (the bridge appends `?api-version=…`; an operator-supplied \
                     query would either merge or override the pinned api-version)"
                )));
            }
            if base.contains('#') {
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "azure api_base {base:?} must not contain a fragment"
                )));
            }
            let override_base = base.trim_end_matches('/').to_string();
            return Ok(Self {
                resource: String::new(),
                deployment: deployment.to_string(),
                api_version: Self::DEFAULT_API_VERSION.to_string(),
                upstream_override: Some(override_base),
            });
        }

        // Bare-resource shorthand (`acme-east` → canonical Azure URL).
        validate_url_token("resource name", base)?;
        Ok(Self {
            resource: base.to_string(),
            deployment: deployment.to_string(),
            api_version: Self::DEFAULT_API_VERSION.to_string(),
            upstream_override: None,
        })
    }

    /// Build the chat-completions URL for this Azure upstream.
    ///
    /// Two shapes:
    ///   - Canonical (no override): `https://<resource>.openai.azure.com/openai/deployments/<deployment>/chat/completions?api-version=<v>`
    ///   - Verbatim override: `<override>/openai/deployments/<deployment>/chat/completions?api-version=<v>`
    ///
    /// The deployment path + api-version are always appended by the
    /// bridge — operators set just the host root in `api_base`,
    /// never a full chat-completions URL (the `?` / `#` rejection
    /// in `resolve()` enforces this).
    pub fn chat_completions_url(&self) -> String {
        let base = self
            .upstream_override
            .clone()
            .unwrap_or_else(|| format!("https://{}.openai.azure.com", self.resource));
        format!(
            "{}/openai/deployments/{}/chat/completions?api-version={}",
            base, self.deployment, self.api_version,
        )
    }
}

/// Reject URL-control characters in operator/customer-supplied tokens
/// that end up in the Azure URL path. Azure resource names and
/// deployment names are documented as `[A-Za-z0-9_-]+`, so anything
/// outside that set is either a misconfig or a URL-injection attempt
/// (e.g. `?api-version=evil` to override the bridge's version pin).
fn validate_url_token(name: &str, value: &str) -> Result<(), BridgeError> {
    if value.is_empty() {
        return Err(BridgeError::InvalidUpstreamConfig(format!(
            "azure {name} is empty (expected an identifier matching [A-Za-z0-9_-]+)"
        )));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(BridgeError::InvalidUpstreamConfig(format!(
            "azure {name} {value:?} contains URL-control characters — \
             must match [A-Za-z0-9_-]+ (no spaces, slashes, dots, query params, or hash)"
        )));
    }
    Ok(())
}

/// Discriminated auth scheme. Today's resource-key deployments keep
/// the verbatim-string secret shape (backward-compat); the AAD path
/// is opted into by encoding the secret as JSON
/// `{tenant_id, client_id, client_secret}`.
///
/// Detection is by the leading character of the trimmed secret —
/// `{` triggers JSON parse, anything else is treated as a literal
/// api-key. Real Azure api-keys are URL-safe base64 strings, never
/// starting with `{`, so the heuristic is unambiguous in practice.
#[derive(Debug)]
pub(crate) enum AzureSecret {
    ApiKey(String),
    Aad(crate::aad_token_mint::AadCredentials),
}

impl AzureSecret {
    /// Parse the inbound `ProviderKey.api_key` into either the api-key
    /// or AAD branch.
    ///
    /// **Audit-aware:** error messages MUST NOT echo raw secret
    /// bytes. The branch heuristic is `starts_with('{')` after
    /// trimming — that test does not panic, returns Bool, no leaks.
    /// The JSON parse error message is fixed (not interpolated from
    /// serde) so partial secret contents can't surface in the error.
    pub(crate) fn parse(secret: &str) -> Result<Self, BridgeError> {
        let trimmed = secret.trim();
        if trimmed.is_empty() {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "provider_key.api_key is empty".into(),
            ));
        }
        if trimmed.starts_with('{') {
            let creds: crate::aad_token_mint::AadCredentials = serde_json::from_str(trimmed)
                .map_err(|_e| {
                    BridgeError::InvalidUpstreamCredentials(
                        "azure provider_key.api_key looks JSON-shaped but failed to parse \
                         as AAD client_credentials \
                         {tenant_id, client_id, client_secret}"
                            .into(),
                    )
                })?;
            creds.validate()?;
            Ok(AzureSecret::Aad(creds))
        } else {
            Ok(AzureSecret::ApiKey(trimmed.to_string()))
        }
    }
}

/// The credential a request built outside the bridge sends to an Azure
/// endpoint, resolved from the Provider Key secret exactly as the bridge
/// resolves it: a verbatim key goes out as the `api-key` header, the JSON
/// client-credentials shape as an Entra ID bearer token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AzureCredential {
    ApiKey(String),
    Bearer(String),
}

/// Process-wide token cache for the callers of [`resolve_credential`].
/// Kept apart from each bridge's own minter; both key their cache by the
/// whole credential, so sharing would only save a mint per process.
static SHARED_TOKEN_MINTER: std::sync::LazyLock<TokenMinter> =
    std::sync::LazyLock::new(|| TokenMinter::new(default_client()));

/// Resolve an Azure Provider Key secret into the credential to send, minting
/// (or reusing a cached) Entra ID token for the client-credentials shape.
pub async fn resolve_credential(secret: &str) -> Result<AzureCredential, BridgeError> {
    match AzureSecret::parse(secret)? {
        AzureSecret::ApiKey(key) => Ok(AzureCredential::ApiKey(key)),
        AzureSecret::Aad(creds) => SHARED_TOKEN_MINTER
            .get_token(&creds)
            .await
            .map(AzureCredential::Bearer),
    }
}

/// Resolved per-request auth header pair the bridge writes onto the
/// outbound request. Exactly ONE of `api_key` / `bearer_token` is
/// `Some`; the other is `None`.
pub(crate) struct AzureAuth {
    pub api_key: Option<String>,
    pub bearer_token: Option<String>,
}

/// Pull the upstream deployment name off the BridgeContext. Azure
/// deployment names (operator-defined in the Azure portal, e.g.
/// `gpt4o-prod`) live on Model.model_name. `req.model` is the
/// customer-facing display name and must NOT be used here.
fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .model_name
        .as_deref()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
}

/// Map an Azure HTTP error response to a [`BridgeError::UpstreamStatus`]
/// carrying Azure's own error message.
///
/// `error.code` is read into [`UpstreamErrorView::kind`] so the
/// envelope-translation layer can derive an OpenAI `code`.
///
/// Azure-specific quirk: content-policy violations nest under
/// `error.inner_error.code` *or* `error.innererror.code` (Azure emits
/// both casings depending on endpoint).
/// `"ResponsibleAIPolicyViolation"` on the inner code overrides the
/// outer `code` so the gateway can recognise the policy hit even when
/// the outer code is the generic `invalid_request_error`.
async fn map_http_error(status: StatusCode, resp: reqwest::Response) -> BridgeError {
    let retry_after = aibp_gateway::parse_retry_after(resp.headers());
    let is_json = aibp_gateway::response_is_json(&resp);
    let body =
        aibp_gateway::read_body_capped(resp, aibp_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES).await;
    // Skip the serde parse on non-JSON bodies (HTML error page from a
    // load-balancer / front door). Same guard as
    // `capture_upstream_error_http`.
    let kind = is_json.then(|| parse_azure_error_code(&body)).flatten();
    let message = aibp_gateway::upstream_error_message(&body);
    // Azure's envelope only has a single `error.code` field (no
    // separate `type`). Downstream OpenAI clients expect both
    // `error.type` AND `error.code` — populate both `kind` and `code`
    // from the upstream token so the translation layer can either
    // pass it through (for OpenAI-compat tokens like
    // `rate_limit_exceeded`) or override with a derived code (for
    // Azure-specific tokens like `DeploymentNotFound`).
    let parsed = kind.as_ref().map(|k| {
        Box::new(aibp_gateway::UpstreamErrorView {
            kind: Some(k.clone()),
            message: (!message.is_empty()).then(|| message.clone()),
            code: Some(k.clone()),
            param: None,
        })
    });
    BridgeError::UpstreamStatus {
        status: status.as_u16(),
        message,
        parsed,
        wire: aibp_gateway::UpstreamWire::AzureOpenAI,
        retry_after,
    }
}

/// Extract the Azure error code from the envelope, applying the
/// `inner_error` / `innererror` content-policy quirk.
fn parse_azure_error_code(body: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Outer {
        error: Inner,
    }
    #[derive(serde::Deserialize)]
    struct Inner {
        code: Option<String>,
        #[serde(rename = "inner_error")]
        inner_error: Option<InnerInner>,
        innererror: Option<InnerInner>,
    }
    #[derive(serde::Deserialize)]
    struct InnerInner {
        code: Option<String>,
    }
    let outer: Outer = serde_json::from_slice(body).ok()?;
    let inner_code = outer
        .error
        .inner_error
        .as_ref()
        .or(outer.error.innererror.as_ref())
        .and_then(|i| i.code.clone());
    // Content-policy violation on `inner_error` overrides the outer
    // generic code.
    if inner_code.as_deref() == Some("ResponsibleAIPolicyViolation") {
        return inner_code;
    }
    outer.error.code
}

/// Wrap a future in the optional deadline. `None` → no timeout.
