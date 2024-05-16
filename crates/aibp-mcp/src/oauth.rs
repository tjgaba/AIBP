//! OAuth 2.0 client-credentials token minting for upstream MCP servers.
//!
//! When an upstream is registered with `auth_type: oauth2`, the gateway mints
//! its own access token at the server's token endpoint (RFC 6749 §4.4, the
//! machine-to-machine grant) and presents it as `Authorization: Bearer
//! <access_token>`. The token is a gateway-held credential: the calling
//! agent's AIBP key is never forwarded upstream, in line with the MCP
//! authorization spec's no-token-passthrough requirement.
//!
//! Tokens are cached process-globally per `(token_url, client_id,
//! client_secret)` triple and reused until shortly before their reported
//! expiry; [`invalidate`] drops an entry early when the upstream rejects the
//! token so the next attempt re-mints.

use std::sync::OnceLock;
use std::time::Duration;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::bridge::{OAuthClientConfig, DEFAULT_UPSTREAM_TIMEOUT};
use crate::error::McpError;
use crate::token_cache::{token_lifetime, TokenCache};

/// Process-global token cache. Concurrent misses for the same key may fetch
/// in parallel (each minted token is valid — last insert wins). Entries are
/// evicted only by 401-invalidation or key rotation, so tokens for deleted
/// servers linger until restart — the map is bounded by the set of distinct
/// configs ever seen (~100 bytes each), which is acceptable.
fn cache() -> &'static TokenCache {
    static CACHE: OnceLock<TokenCache> = OnceLock::new();
    CACHE.get_or_init(|| TokenCache::new(None))
}

/// Shared HTTP client for token fetches, bounded per request by the same
/// default deadline as any other upstream MCP operation. Redirects are
/// disabled: a token endpoint never legitimately redirects, and following one
/// would re-POST the secret-bearing form to wherever it points (307/308 keep
/// the body; a chain may even downgrade to plain HTTP).
pub(crate) fn http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        aibp_gateway::client_builder()
            .timeout(DEFAULT_UPSTREAM_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            // Building a client with only a timeout and redirect policy set
            // cannot fail on any supported platform; fall back to the default
            // client if it does.
            .unwrap_or_default()
    })
}

/// Cache key over every field that shapes the minted token: token endpoint,
/// client identity, client secret, and the requested scopes. Two servers
/// sharing one OAuth client but requesting different scopes must never share
/// a token (one would be presented a token minted for the other's scopes).
/// The secret is folded in as a digest — never in plaintext — so a rotated
/// secret can never reuse the previous secret's token. Each component is
/// length-prefixed so no crafted field value can shift a boundary and make
/// two distinct configs collide.
fn cache_key(cfg: &OAuthClientConfig) -> String {
    let secret_digest = hex::encode(Sha256::digest(cfg.client_secret.as_bytes()));
    let joined_scopes = cfg.scopes.join(" ");
    format!(
        "{}:{}\x1f{}:{}\x1f{}\x1f{}:{}",
        cfg.token_url.len(),
        cfg.token_url,
        cfg.client_id.len(),
        cfg.client_id,
        secret_digest,
        joined_scopes.len(),
        joined_scopes
    )
}

/// Return the cached access token for `cfg`, minting a fresh one at the token
/// endpoint on a miss or when the cached token is within
/// [`crate::token_cache::EXPIRY_SKEW`] of expiry.
///
/// A config missing `client_id`, the client secret, or `token_url` fails here
/// with a clean error (no panic): the mis-configured server simply becomes
/// unavailable, like any upstream that cannot be reached.
pub(crate) async fn get_or_fetch(cfg: &OAuthClientConfig) -> Result<String, McpError> {
    if cfg.token_url.is_empty() || cfg.client_id.is_empty() || cfg.client_secret.is_empty() {
        return Err(McpError::Connect(
            "oauth2 upstream auth requires client_id, secret (the OAuth client secret), \
             and token_url"
                .to_string(),
        ));
    }

    let key = cache_key(cfg);
    if let Some(token) = cache().get(&key) {
        return Ok(token);
    }

    let (access_token, lifetime) = fetch_token(cfg).await?;
    cache().insert(key, &access_token, lifetime);
    Ok(access_token)
}

/// Drop the cached token for `cfg`, forcing the next [`get_or_fetch`] to
/// re-mint. Called when the upstream rejects the presented token with `401`
/// (revoked, or expired earlier than `expires_in` promised).
pub(crate) fn invalidate(cfg: &OAuthClientConfig) {
    cache().remove(&cache_key(cfg));
}

/// Token endpoint success payload (RFC 6749 §5.1). Unknown fields (`scope`,
/// `refresh_token`, …) are ignored; `token_type` is not needed — the gateway
/// always presents the token as `Bearer`.
#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    #[serde(default)]
    expires_in: Option<u64>,
}

/// POST the client-credentials grant to the token endpoint and return the
/// minted `(access_token, lifetime)`.
///
/// Error hygiene: the request carries the client secret, so the form body is
/// never logged or echoed into errors; error responses are reported by status
/// only (identity providers may reflect request parameters into their error
/// payloads).
async fn fetch_token(cfg: &OAuthClientConfig) -> Result<(String, Duration), McpError> {
    let mut form: Vec<(&str, &str)> = vec![
        ("grant_type", "client_credentials"),
        ("client_id", cfg.client_id.as_str()),
        ("client_secret", cfg.client_secret.as_str()),
    ];
    let joined_scopes;
    if !cfg.scopes.is_empty() {
        joined_scopes = cfg.scopes.join(" ");
        form.push(("scope", joined_scopes.as_str()));
    }

    let response = http_client()
        .post(&cfg.token_url)
        .form(&form)
        .send()
        .await
        .map_err(|e| {
            // reqwest transport errors describe the connection (and may name
            // the non-secret token_url), never the form body.
            McpError::Connect(format!("upstream OAuth token request failed: {e}"))
        })?;

    let status = response.status();
    if !status.is_success() {
        return Err(McpError::Connect(format!(
            "upstream OAuth token endpoint returned HTTP {status}"
        )));
    }

    let token: TokenResponse = response.json().await.map_err(|_| {
