//! The upstream MCP client, behind the [`McpBridge`] trait.
//!
//! A bridge owns one live MCP session to a single upstream server (Streamable
//! HTTP transport) and exposes just the two operations the gateway needs in
//! this first cut: enumerate the server's tools, and invoke one. Aggregating
//! many bridges into the downstream-facing `/mcp` endpoint, tool namespacing,
//! and wiring into the shared guardrail/quota pipeline come in later steps —
//! this layer only proves a governed tunnel to one real upstream.
//!
//! All `rmcp` types are converted to this crate's own DTOs at the boundary so
//! the rest of the data plane never depends on the SDK directly. That keeps
//! rmcp's still-moving API contained to this file.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use aibp_core::{McpAuthType, McpServer};
use async_trait::async_trait;
use http::{HeaderName, HeaderValue};
use rmcp::model::{CallToolRequestParams, CallToolResponse, ClientInfo, ProtocolVersion};
use rmcp::service::{ClientInitializeError, RoleClient, RunningService};
use rmcp::transport::streamable_http_client::{
    StreamableHttpClientTransportConfig, StreamableHttpError,
};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::ClientCacheConfig;
use rmcp::{ClientLifecycleMode, ClientServiceExt};

use crate::error::McpError;
use crate::token_exchange::{SubjectToken, TokenExchangeAuth, TokenExchangeConfig};

/// Default deadline for a single upstream operation (connect / list / call).
/// rmcp's high-level client sets no request timeout and reqwest has no default
/// one, so without this a hung or slow upstream pins the gateway request task
/// indefinitely. Overridable per upstream via [`McpUpstream::with_timeout`].
pub const DEFAULT_UPSTREAM_TIMEOUT: Duration = Duration::from_secs(30);

/// Shared HTTP client for every rmcp streamable-http transport, with the
/// deployment's `upstream.*` connection settings applied.
///
/// rmcp pins its own reqwest line (0.13 — see Cargo.toml), so the shared
/// `aibp_gateway::client_builder()` (workspace reqwest) cannot be handed
/// to it directly; this is the sanctioned second construction site that
/// applies the SAME `upstream_http::config()` values to rmcp's reqwest.
///
/// What this changes vs rmcp's `default_http_client()`:
/// - a connect timeout exists at all (rmcp sets none, so a black-holed
///   upstream was bounded only by the coarse per-operation deadline —
///   the actual bug this fixes);
/// - connection POOLING turns ON. rmcp deliberately disables idle
///   pooling (`pool_max_idle_per_host(0)`) to dodge ~40 ms delayed-ACK
///   stalls on reused connections; here reuse wins — every other
///   outbound path pools under `upstream.*` management, and per-call
///   TCP+TLS handshakes to a remote MCP server cost far more than the
///   stall rmcp avoids. An operator can restore rmcp's behaviour with
///   `upstream.pool_max_idle_per_host: 0`;
/// - the TCP keepalive triple moves from reqwest's default 15 s/15 s/3
///   to the deployment's 60 s/30 s/5;
/// - the deployment's `upstream.tls` trust decision applies here too. An
///   MCP server behind an enterprise CA is exactly as common as a model
///   endpoint behind one, and the PEM has to be re-parsed rather than
///   reused because rmcp's `Certificate` is a different crate version's
///   type than the one `upstream_tls` caches for the workspace line.
///
/// One client for all MCP upstreams = one shared pool, matching how the
/// provider bridges share theirs (auth is injected per-request by the
/// transport, never client-wide).
fn shared_http_client() -> rmcp_reqwest::Client {
    static CLIENT: std::sync::OnceLock<rmcp_reqwest::Client> = std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let cfg = aibp_gateway::upstream_http::config();
            let mut b = rmcp_reqwest::Client::builder()
                // rmcp pins its own reqwest major, so this client cannot
                // be built from `client_builder()` — but it resolves
                // through the same process-wide cache, via that crate
                // version's own resolver trait.
                .dns_resolver(std::sync::Arc::new(CachedResolver))
                .pool_idle_timeout(cfg.pool_idle_timeout)
                .tcp_keepalive(cfg.tcp_keepalive);
            if let Some(d) = cfg.connect_timeout {
                b = b.connect_timeout(d);
            }
            if let Some(d) = cfg.tcp_keepalive_interval {
                b = b.tcp_keepalive_interval(d);
            }
            if let Some(n) = cfg.tcp_keepalive_retries {
                b = b.tcp_keepalive_retries(n);
            }
            if let Some(n) = cfg.pool_max_idle_per_host {
                b = b.pool_max_idle_per_host(n);
            }
            if let Some(pem) = &cfg.tls.extra_ca_pem {
                // Already validated at boot by `TlsSettings::load`; a
                // failure here would mean rmcp's reqwest disagrees with
                // ours about the same bytes, which is worth a loud line
                // rather than a silently untrusting client.
                match rmcp_reqwest::Certificate::from_pem_bundle(pem) {
                    Ok(roots) => {
                        for root in roots {
                            b = b.add_root_certificate(root);
                        }
                    }
                    Err(e) => tracing::error!(
                        error = %e,
                        "upstream.tls.ca_file not applied to MCP upstream connections"
                    ),
                }
            }
            if let Some(configured) = &cfg.tls.client_identity {
                match rmcp_reqwest::Identity::from_pem(&configured.joined()) {
                    Ok(identity) => b = b.identity(identity),
                    Err(e) => tracing::error!(
                        error = %e,
                        "upstream.tls client identity not applied to MCP upstream connections"
                    ),
                }
            }
            if !cfg.tls.verify {
                b = b.danger_accept_invalid_certs(true);
            }
            b.build().unwrap_or_else(|_| rmcp_reqwest::Client::new())
        })
        .clone()
}

/// The workspace DNS cache, behind rmcp's reqwest major's resolver trait.
struct CachedResolver;

impl rmcp_reqwest::dns::Resolve for CachedResolver {
    fn resolve(&self, name: rmcp_reqwest::dns::Name) -> rmcp_reqwest::dns::Resolving {
        let cache = aibp_gateway::dns_cache::shared();
        Box::pin(async move {
            let addrs = cache.lookup(name.as_str()).await?;
            Ok(
                Box::new(addrs.iter().copied().collect::<Vec<_>>().into_iter())
                    as rmcp_reqwest::dns::Addrs,
            )
        })
    }
}

/// Header carrying the gateway-held key for `api_key` upstream auth.
const API_KEY_HEADER: &str = "x-api-key";

/// How the gateway authenticates to an upstream MCP server. Every variant but
/// [`McpAuth::Delegate`] is a gateway-held credential — a Bearer, an API key,
/// or an OAuth token the gateway mints or exchanges itself — and none of them
/// is ever exposed to the calling agent.
///
/// Relaying the CALLER's own credentials is a separate, opt-in mechanism
/// ([`McpUpstream::forwarded_client_headers`], from the server's
/// `forward_client_headers`), never a property of this enum. The normative
/// rule it has to respect is the audience one — a server "MUST only accept
/// tokens specifically intended for themselves" (MCP authorization,
/// 2025-06-18 and later) — so relaying is for an internal server that reads
/// the claims of a token its own identity provider issued, not for one that
/// validates `aud` against itself. There is no normative prohibition on the
/// relay itself; the "token passthrough is forbidden" wording lives in a
/// non-normative security best-practices guide.
#[derive(Clone)]
pub enum McpAuth {
    /// No upstream auth — the server is reachable as-is.
    None,
    /// Send `Authorization: Bearer <token>` on every upstream request. The
    /// token is the raw value, without the `Bearer ` prefix.
    Bearer(String),
    /// Send `x-api-key: <key>` on every upstream request.
    ApiKey(String),
    /// OAuth 2.0 client credentials (RFC 6749 §4.4): mint an access token at
    /// the configured token endpoint and send it as `Authorization: Bearer
    /// <access_token>`. The token is gateway-minted and gateway-held — never
    /// the caller's credential (see [`crate::oauth`]).
    OAuth2(OAuthClientConfig),
    /// Relay the caller's own `Authorization` value unchanged — the one the
    /// caller did NOT authenticate to the gateway with. `None` reaches the
    /// upstream without credentials.
    Delegate(Option<HeaderValue>),
    /// Exchange the caller's verified token for an upstream access token and
    /// send it as `Authorization: Bearer <access_token>` (see
    /// [`crate::token_exchange`]).
    TokenExchange(TokenExchangeAuth),
}

/// The calling agent's own credentials, resolved per request by the proxy,
/// for the auth types that act for the caller rather than with a
/// gateway-held credential.
#[derive(Clone, Default)]
pub struct CallerCredentials {
    /// The caller's `Authorization` header when it was not what the gateway
    /// admitted the request with — the upstream token an `oauth_delegate`
    /// server receives.
    pub delegated_authorization: Option<HeaderValue>,
    /// The bearer token the gateway verified through a JWT trust provider on
    /// this request — the only token an `oauth2_token_exchange` server
    /// exchanges.
    pub subject_token: Option<Arc<str>>,
}

impl std::fmt::Debug for CallerCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallerCredentials")
            .field(
                "delegated_authorization",
                &self
                    .delegated_authorization
                    .as_ref()
                    .map(|_| "***redacted***"),
            )
            .field(
                "subject_token",
                &self.subject_token.as_ref().map(|_| "***redacted***"),
            )
            .finish()
    }
}

/// Client-credentials parameters for [`McpAuth::OAuth2`].
#[derive(Clone)]
pub struct OAuthClientConfig {
    /// OAuth client identifier (non-secret).
    pub client_id: String,
    /// OAuth client secret. Redacted from `Debug` like every other
    /// gateway-held credential in this module.
    pub client_secret: String,
    /// Token endpoint URL the credentials are exchanged at (non-secret).
    pub token_url: String,
    /// Scopes to request, joined with spaces into the `scope` parameter.
    pub scopes: Vec<String>,
}

// Hand-written for the same reason as `McpAuth`'s: the client secret must
// never land in logs via `{:?}`. The non-secret fields stay visible — they
// are what an operator needs to identify the token exchange being logged.
impl std::fmt::Debug for OAuthClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthClientConfig")
            .field("client_id", &self.client_id)
            .field("client_secret", &"***redacted***")
            .field("token_url", &self.token_url)
            .field("scopes", &self.scopes)
            .finish()
    }
}

// Hand-written so the gateway-held token never lands in logs via `{:?}`. This
// crate is the credential holder; a derived `Debug` would print the bearer in
// plaintext the moment any caller logs an upstream.
impl std::fmt::Debug for McpAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            McpAuth::None => f.write_str("None"),
            McpAuth::Bearer(_) => f.write_str("Bearer(***redacted***)"),
            McpAuth::ApiKey(_) => f.write_str("ApiKey(***redacted***)"),
            // Delegates to the redacting `OAuthClientConfig` impl above.
            McpAuth::OAuth2(cfg) => f.debug_tuple("OAuth2").field(cfg).finish(),
            McpAuth::Delegate(value) => f
                .debug_tuple("Delegate")
                .field(&value.as_ref().map(|_| "***redacted***"))
                .finish(),
            McpAuth::TokenExchange(auth) => f.debug_tuple("TokenExchange").field(auth).finish(),
        }
    }
}

/// The MCP protocol revision the bridge opens an upstream session with.
///
/// Explicit, never probed: a server that does not speak the configured
/// revision produces a visible connect failure instead of a silent
/// cross-generation downgrade. (Automatic fallback is how version and
/// session context ends up crossing the protocol boundary — the bug class
/// sibling gateways are currently working through.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpProtocol {
    /// Open with the `initialize` handshake and negotiate among the
    /// pre-2026 protocol revisions. Works with every legacy server and with
    /// `2026-07-28` servers that keep backward compatibility.
    #[default]
    LegacyHandshake,
    /// The stateless MCP `2026-07-28` revision: handshake-free
    /// `server/discover` startup, self-contained per-request metadata.
    /// Required for servers that no longer answer `initialize`.
    V20260728,
}

/// Connection parameters for a single upstream MCP server.
#[derive(Clone)]
pub struct McpUpstream {
    /// The server's Streamable HTTP MCP endpoint, e.g.
    /// `https://api.example.com/mcp`.
    pub url: String,
    /// Upstream authentication, held gateway-side.
    pub auth: McpAuth,
    /// Per-operation deadline. Defaults to [`DEFAULT_UPSTREAM_TIMEOUT`].
    pub timeout: Duration,
    /// Protocol revision the session is opened with. Defaults to the
    /// legacy `initialize` handshake.
    pub protocol: McpProtocol,
    /// Inbound client headers this server's `forward_client_headers`
    /// admits, resolved per request against the calling agent's own
    /// request. Empty when the server configures none, or when nothing the
    /// agent sent matched.
    ///
    /// Independent of `auth`, which stays the gateway's own credential —
    /// except when both name the same header, where the forwarded value
    /// wins and the gateway's is not sent at all.
    pub forwarded_client_headers: Vec<(HeaderName, HeaderValue)>,
}

// Manual so a `Bearer` token cannot leak through `McpUpstream`'s `Debug`
// (delegates to the redacting `McpAuth` impl above).
impl std::fmt::Debug for McpUpstream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpUpstream")
            .field("url", &self.url)
            .field("auth", &self.auth)
            .field("timeout", &self.timeout)
            .field("protocol", &self.protocol)
            .field(
                // Names only: a forwarded header may be the caller's own
                // credential.
                "forwarded_client_headers",
                &self
                    .forwarded_client_headers
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl McpUpstream {
    /// Build an unauthenticated upstream with the default timeout.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            auth: McpAuth::None,
            timeout: DEFAULT_UPSTREAM_TIMEOUT,
            protocol: McpProtocol::default(),
            forwarded_client_headers: Vec::new(),
        }
    }

    /// Deliver the client headers this server forwards, as already
    /// resolved against the inbound request.
    pub fn with_forwarded_client_headers(
        mut self,
        forwarded: Vec<(HeaderName, HeaderValue)>,
    ) -> Self {
        self.forwarded_client_headers = forwarded;
        self
    }

    /// Select the protocol revision the session is opened with.
    pub fn with_protocol(mut self, protocol: McpProtocol) -> Self {
        self.protocol = protocol;
        self
    }

    /// Set Bearer auth (raw token, no `Bearer ` prefix).
    pub fn with_bearer(mut self, token: impl Into<String>) -> Self {
        self.auth = McpAuth::Bearer(token.into());
