//! OAuth token exchange on behalf of the caller (`auth_type:
//! oauth2_token_exchange`).
//!
//! The gateway trades the caller's own bearer token (the *subject*, which it
//! verified itself through a JWT trust provider on the same request) for an
//! access token issued for the upstream server, and presents that token
//! upstream. The subject never leaves the gateway except towards the token
//! endpoint.
//!
//! Exchanged tokens are cached process-globally, keyed on a digest of the
//! subject token, the whole exchange configuration and the server, so two
//! callers can never share an entry, and reused until shortly before their
//! reported expiry. [`invalidate`] drops an entry when the upstream rejects
//! the token. Concurrent misses on one key share a single exchange.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use aibp_core::McpTokenExchangeProfile;
use futures::future::{BoxFuture, FutureExt, Shared};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::error::{McpError, TokenExchangeFailure};
use crate::token_cache::{token_lifetime, TokenCache};

/// RFC 7523 JWT bearer grant, which Microsoft Entra ID's On-Behalf-Of flow
/// is built on.
const JWT_BEARER_GRANT: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";

/// RFC 6749 §5.2 error codes that blame the gateway's own client
/// registration or configuration rather than the caller's token, so a
/// fresh caller sign-in cannot fix them.
const GATEWAY_FAULT_ERRORS: &[&str] = &[
    "invalid_client",
    "unauthorized_client",
    "unsupported_grant_type",
    "invalid_target",
    "invalid_scope",
];

/// RFC 8693 token types that are not an access token, which the gateway
/// must not present upstream as a bearer even if the endpoint labels it so.
const NON_ACCESS_TOKEN_TYPES: &[&str] = &[
    "urn:ietf:params:oauth:token-type:refresh_token",
    "urn:ietf:params:oauth:token-type:id_token",
    "urn:ietf:params:oauth:token-type:saml1",
    "urn:ietf:params:oauth:token-type:saml2",
];

/// Ceiling on cached exchanged tokens. Entries are per caller token, so
/// unlike the client-credentials cache this one grows with traffic; past
/// the ceiling, expired entries are purged first and then the ones closest
/// to expiry.
const MAX_CACHED_TOKENS: usize = 10_000;

/// Exchange parameters for one upstream server.
#[derive(Clone)]
pub struct TokenExchangeConfig {
    /// `None` only on a row the write path would have refused; it fails
    /// as misconfigured rather than guess a protocol.
    pub profile: Option<McpTokenExchangeProfile>,
    /// Token endpoint URL (non-secret).
    pub token_url: String,
    /// The gateway's OAuth client identifier (non-secret).
    pub client_id: String,
    /// The gateway's OAuth client secret. Redacted from `Debug`.
    pub client_secret: String,
    /// Scopes requested for the upstream token, joined with spaces.
    pub scopes: Vec<String>,
    /// Identifies the upstream server the exchanged token is for, folded
    /// into the cache key.
    pub server: String,
}

impl std::fmt::Debug for TokenExchangeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenExchangeConfig")
            .field("profile", &self.profile)
            .field("token_url", &self.token_url)
            .field("client_id", &self.client_id)
            .field("client_secret", &"***redacted***")
            .field("scopes", &self.scopes)
            .field("server", &self.server)
            .finish()
    }
}

fn cache() -> &'static TokenCache {
    static CACHE: OnceLock<TokenCache> = OnceLock::new();
    CACHE.get_or_init(|| TokenCache::new(Some(MAX_CACHED_TOKENS)))
}

/// One exchange in progress, awaited by every concurrent miss on its key.
/// Its outcome — token or failure — goes to all of them; it leaves the map
/// when it completes, so a failure is never served to a later request.
type Flight = Shared<BoxFuture<'static, Result<String, TokenExchangeFailure>>>;

fn inflight() -> &'static Mutex<HashMap<String, Flight>> {
    static INFLIGHT: OnceLock<Mutex<HashMap<String, Flight>>> = OnceLock::new();
    INFLIGHT.get_or_init(|| Mutex::new(HashMap::new()))
}

/// SHA-256 over every input that shapes the exchanged token, each
/// length-prefixed so no field value can shift a boundary. Nothing secret
/// is held in the key itself.
fn cache_key(cfg: &TokenExchangeConfig, subject: &str) -> String {
    let profile = match cfg.profile {
        Some(McpTokenExchangeProfile::EntraObo) => "entra_obo",
        None => "",
    };
    let scopes = cfg.scopes.join(" ");
    let mut hasher = Sha256::new();
    for part in [
        subject,
