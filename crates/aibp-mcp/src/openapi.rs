//! OpenAPI-backed MCP bridge (`type: openapi`).
//!
//! Instead of tunnelling to a real upstream MCP server, this bridge generates
//! the tool surface itself from a registered OpenAPI 3.x document and executes
//! `tools/call` as plain HTTP requests against the API's base URL. Each
//! `paths` operation becomes one tool; the gateway-held credential is injected
//! on every outbound request and is never visible to the calling agent.
//!
//! The generation rules follow LiteLLM's `openapi_to_mcp_generator` so tool
//! names and argument shapes stay familiar across gateways: the tool name is
//! the sanitized `operationId` (fallback `<method>_<path>`), path/query
//! parameters become top-level schema properties, and a JSON request body
//! becomes a single `body` property. Two deliberate improvements over the
//! baseline: local `$ref`s are resolved (bounded) so referenced schemas keep
//! their shape, and a non-2xx response is flagged `is_error` so the agent can
//! react to a failed call.
//!
//! The spec is read from the resource snapshot (shared, never re-fetched at
//! runtime): the control plane validates and materializes it at write time, so
//! the tool set only changes when the resource does. The generation itself is
//! [`aibp_core::mcp_openapi`], shared with the resource loaders, which reject
//! a document it yields no tools from.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use aibp_core::mcp_openapi::{generate, GeneratedTool};
use aibp_core::snapshot::ResourceTable;
use aibp_core::{McpAuthType, McpServer, ResourceEntry};
use async_trait::async_trait;
use percent_encoding::{utf8_percent_encode, AsciiSet, CONTROLS};
use serde_json::{json, Map, Value};

use crate::bridge::{McpBridge, McpTool, McpToolResult, OAuthClientConfig};
use crate::error::McpError;

/// Header the API key is sent under for `auth_type: api_key` when the
/// resource sets no `api_key_header`.
pub const DEFAULT_API_KEY_HEADER: &str = "x-api-key";

/// Everything except RFC 3986 unreserved characters is percent-encoded when a
/// path parameter value is substituted into the URL template.
const PATH_SEGMENT_ENCODE: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'%')
    .add(b'/')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'`')
    .add(b'{')
    .add(b'}')
    .add(b'\\')
    .add(b'^')
    .add(b'|')
    .add(b'&')
    .add(b'+')
    .add(b',')
    .add(b':')
    .add(b';')
    .add(b'=')
    .add(b'@')
    .add(b'[')
    .add(b']')
    .add(b'!')
    .add(b'$')
    .add(b'\'')
    .add(b'(')
    .add(b')')
    .add(b'*');

/// Shared HTTP client for generated tool calls: the process-wide upstream
/// connection settings, no redirect following (a redirect could re-send the
/// gateway-held credential to a host the operator never configured).
fn http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        aibp_gateway::client_builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("failed to build openapi tool HTTP client")
    })
}

/// [`McpBridge`] over an OpenAPI-backed `mcp_server` resource. Holds the
/// snapshot entry (`Arc`, shared with the snapshot) so the spec is never
/// deep-cloned per request.
pub struct OpenApiBridge {
    entry: Arc<ResourceEntry<McpServer>>,
    timeout: Duration,
    /// Inbound client headers this server's `forward_client_headers`
    /// admits, resolved per request against the calling agent's own
    /// request and delivered to the REST API behind these tools.
    forwarded_client_headers: Vec<(reqwest::header::HeaderName, reqwest::header::HeaderValue)>,
    /// The calling agent's own credentials, read by `oauth_delegate` and
    /// `oauth2_token_exchange`.
    caller: crate::bridge::CallerCredentials,
}

impl OpenApiBridge {
    pub fn new(entry: Arc<ResourceEntry<McpServer>>) -> Self {
        let timeout = entry
            .value
            .timeout_ms
            .map(Duration::from_millis)
            .unwrap_or(crate::bridge::DEFAULT_UPSTREAM_TIMEOUT);
        Self {
            entry,
            timeout,
            forwarded_client_headers: Vec::new(),
            caller: crate::bridge::CallerCredentials::default(),
        }
    }

    /// Deliver the calling agent's own credentials for the auth types that
    /// act for the caller.
    pub fn with_caller_credentials(mut self, caller: crate::bridge::CallerCredentials) -> Self {
        self.caller = caller;
        self
    }

    fn token_exchange(&self) -> crate::token_exchange::TokenExchangeAuth {
        crate::token_exchange::TokenExchangeAuth {
            config: crate::bridge::token_exchange_config(self.server()),
            subject: self
                .caller
                .subject_token
                .clone()
                .map(crate::token_exchange::SubjectToken),
        }
    }

    /// Deliver the client headers this server forwards, as already
    /// resolved against the inbound request.
    pub fn with_forwarded_client_headers(
        mut self,
        forwarded: Vec<(reqwest::header::HeaderName, reqwest::header::HeaderValue)>,
    ) -> Self {
        self.forwarded_client_headers = forwarded;
        self
    }

    fn server(&self) -> &McpServer {
        &self.entry.value
    }

    /// This server's tool set, generated once per row version.
    ///
    /// The aggregating `/mcp` endpoint builds a bridge per enabled server
    /// per request, and both `tools/list` and `tools/call` ask for the
    /// tools — so without this every call walked every registered
    /// server's whole OpenAPI document, resolving `$ref`s and building a
    /// JSON Schema per operation (AIBP-Cloud#1542).
    fn tools(&self) -> Result<Arc<Vec<GeneratedTool>>, McpError> {
        let spec = self.server().spec.as_ref().ok_or_else(|| {
            McpError::Request("openapi server has no spec configured".to_string())
        })?;
        // Row identity is the snapshot's `Arc`: a copy-on-write publish
        // shares rows it did not change, so the same allocation means the
        // same spec. The cache keeps its own `Arc`, so the address cannot
        // be recycled underneath it.
        if let Some(hit) = lookup_tools(&self.entry) {
            return Ok(hit);
        }
        // Generated with the lock RELEASED. One lock serves every
        // registered server, so holding it across the spec walk would
        // make one server's miss block every other server's hit — and a
        // write that replaces one row makes the aggregating endpoint's
        // concurrent requests all miss at once. The cost is that a race
        // may generate the same tool set twice; the second insert simply
        // replaces the first, and both are equal.
        let tools = Arc::new(generate_tools(spec)?);
        let mut cache = tool_cache();
        cache.by_id.insert(
            self.entry.id.clone(),
            CachedTools {
                row: Arc::clone(&self.entry),
                tools: Arc::clone(&tools),
            },
        );
        Ok(tools)
    }

    /// Inject the gateway-held credential for this server. For `oauth2` this
    /// mints (or reuses) an access token via the shared token cache.
    async fn apply_auth(
        &self,
        request: reqwest::RequestBuilder,
        deadline: tokio::time::Instant,
    ) -> Result<reqwest::RequestBuilder, McpError> {
        let server = self.server();
        // A forwarded client header wins the slot it names:
        // `RequestBuilder::header` appends, so filling a slot twice would
        // put two credentials on the wire and let the REST API pick
        // between them.
        //
        // The claimed set is read before anything fills a slot, so
        // suppressing the server credential and delivering the forwarded
        // value cannot disagree.
        let forwarded = &self.forwarded_client_headers;
        let claims = |name: &str| forwarded.iter().any(|(n, _)| n.as_str() == name);
        let api_key_header = server
            .api_key_header
            .as_deref()
            .filter(|h| !h.is_empty())
            .unwrap_or(DEFAULT_API_KEY_HEADER);
        let request = match server.auth_type {
            McpAuthType::None => request,
            McpAuthType::Bearer if claims("authorization") => request,
            McpAuthType::Bearer => request.bearer_auth(server.secret.as_deref().unwrap_or("")),
            McpAuthType::ApiKey if claims(api_key_header.to_ascii_lowercase().as_str()) => request,
            McpAuthType::ApiKey => {
                request.header(api_key_header, server.secret.as_deref().unwrap_or(""))
            }
            McpAuthType::OAuth2 if claims("authorization") => request,
            McpAuthType::OAuth2 => {
                let token = tokio::time::timeout_at(
                    deadline,
                    crate::oauth::get_or_fetch(&self.oauth_config()),
                )
                .await
                .map_err(|_| tool_call_timed_out())??;
                request.bearer_auth(token)
            }
            McpAuthType::OauthDelegate if claims("authorization") => request,
            McpAuthType::OauthDelegate => match &self.caller.delegated_authorization {
                Some(value) => {
                    let mut value = value.clone();
                    value.set_sensitive(true);
                    request.header(reqwest::header::AUTHORIZATION, value)
                }
                None => request,
            },
            McpAuthType::OAuth2TokenExchange if claims("authorization") => request,
            McpAuthType::OAuth2TokenExchange => {
                request.bearer_auth(self.token_exchange().token(deadline).await?)
            }
        };
        Ok(forwarded.iter().fold(request, |req, (name, value)| {
            req.header(name.clone(), value.clone())
        }))
    }

    fn oauth_config(&self) -> OAuthClientConfig {
        let server = self.server();
