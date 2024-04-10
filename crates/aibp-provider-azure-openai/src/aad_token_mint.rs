//! Azure AD (Entra ID) `client_credentials` OAuth2 flow + token cache
//! for the Azure OpenAI Service bridge.
//!
//! Unlike Vertex (JWT-bearer assertion grant with RS256 signing),
//! Azure AAD's `client_credentials` flow is a straight form-encoded
//! POST — no JWT signing on the gateway side:
//!
//! ```text
//! POST https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token
//!   Content-Type: application/x-www-form-urlencoded
//!
//!   grant_type=client_credentials
//!   &client_id=<app-registration-uuid>
//!   &client_secret=<rotation-managed-secret>
//!   &scope=https://cognitiveservices.azure.com/.default
//! ```
//!
//! Response: `{access_token, expires_in, token_type: "Bearer"}`. The
//! customer then sends `Authorization: Bearer <access_token>` on every
//! Azure OpenAI request — replacing the `api-key:` header used by the
//! resource-key scheme.
//!
//! Cache is keyed by a fingerprint of the whole credential: two
//! distinct AAD app registrations under the same tenant must NOT share
//! a token slot, and neither must a rotated `client_secret` and the
//! secret it replaced. Refresh ~60s before upstream-reported expiry so
//! an in-flight request never lands on an expired token.
//!
//! 5xx from the token endpoint surfaces as `BridgeError::UpstreamStatus`
//! with `Retry-After` propagated (transient AAD outage should hit the
//! cooldown layer, not the operator-must-fix path). 4xx remains
//! `BridgeError::Config` — `invalid_client` / `unauthorized_client` /
//! revoked secret IS operator-actionable. Pattern mirrors
//! `aibp-provider-vertex::token_mint` after the audit on
//! ai-gateway#387.
//!
//! # References
//!
//! - Microsoft identity platform — client credentials grant flow:
//!   <https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-client-creds-grant-flow>
//! - Azure OpenAI authentication (Entra ID section):
//!   <https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/managed-identity>
//! - OAuth2 `client_credentials` spec (RFC 6749 §4.4):
//!   <https://www.rfc-editor.org/rfc/rfc6749#section-4.4>

use aibp_gateway::{credential_fingerprint, BridgeError};
use reqwest::Client;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

/// Default scope for Azure OpenAI Service. Per Microsoft's docs the
/// `.default` suffix tells AAD to issue a token covering every
/// permission the app registration is configured for — the standard
/// pattern for non-interactive service-to-service auth.
const AZURE_OPENAI_SCOPE: &str = "https://cognitiveservices.azure.com/.default";

/// Refresh cached tokens at least this many seconds before their
/// reported expiry. Prevents a request from picking up a token that
/// expires while the request is mid-flight.
const TOKEN_REFRESH_SAFETY_MARGIN: Duration = Duration::from_secs(60);

/// AAD app-registration credentials for the `client_credentials`
/// grant. Field names match the JSON shape an operator pastes
/// directly from the Azure portal's "Certificates & secrets" view.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AadCredentials {
    /// AAD tenant UUID (or vanity domain). Embedded in the token
    /// endpoint URL path.
    pub tenant_id: String,
    /// App-registration (application) UUID.
    pub client_id: String,
    /// Client secret value (NOT the secret id). Confidential.
    pub client_secret: String,
    /// Optional AAD authority host override. Absent for the common
    /// public-cloud case, which defaults to
    /// `https://login.microsoftonline.com`. Set when the tenant lives
    /// in an Azure national / sovereign cloud whose AAD authority
    /// differs from public Azure:
    ///   - US Government: `https://login.microsoftonline.us`
    ///   - China (21Vianet): `https://login.chinacloudapi.cn`
    ///
    /// per Microsoft's national-cloud authentication endpoints table
    /// <https://learn.microsoft.com/en-us/entra/identity-platform/authentication-national-cloud>
    /// (the same value the Azure SDK reads from the
    /// `AZURE_AUTHORITY_HOST` environment variable). Must be a bare
    /// http(s) origin — the bridge interpolates the tenant and the
    /// `/oauth2/v2.0/token` path itself.
    #[serde(default)]
    pub authority_host: Option<String>,
}

impl AadCredentials {
    /// Cheap shape validation at parse time. Tenant id / client id
    /// must not contain URL-control characters (so we can interpolate
    /// the tenant into the token endpoint path without injection).
    pub fn validate(&self) -> Result<(), BridgeError> {
        for (name, value) in [
            ("tenant_id", &self.tenant_id),
            ("client_id", &self.client_id),
            ("client_secret", &self.client_secret),
        ] {
            if value.is_empty() {
                return Err(BridgeError::InvalidUpstreamCredentials(format!(
                    "azure aad credentials.{name} is empty"
                )));
            }
        }
        for (name, value) in [
            ("tenant_id", &self.tenant_id),
            ("client_id", &self.client_id),
        ] {
            if value.contains('/')
                || value.contains('?')
                || value.contains('#')
                || value.contains(' ')
                || value.contains('\t')
                || value.contains('\n')
                || value.contains("..")
            {
                return Err(BridgeError::InvalidUpstreamCredentials(format!(
                    "azure aad credentials.{name} {value:?} contains URL-control \
                     characters — reject `/`, `?`, `#`, whitespace, `..`"
                )));
            }
        }
        // Optional authority_host: when present it becomes the origin
        // of the token-endpoint URL, so it must be a bare http(s)
        // origin. Mirrors the Vertex `resolve_api_base` validation
        // (PR #392) — reject query / fragment first, then enforce the
        // scheme.
        if let Some(host) = self
            .authority_host
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if host.contains('?') || host.contains('#') {
                return Err(BridgeError::InvalidUpstreamConfig(
                    "azure aad credentials.authority_host must be a bare origin — \
                     reject query (?), fragment (#)"
                        .into(),
                ));
            }
            if !(host.starts_with("https://") || host.starts_with("http://")) {
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "azure aad credentials.authority_host must use http:// or https:// \
                     scheme, got {host:?}"
                )));
            }
            // Reject an embedded path component — only `scheme://host[:port]`
            // is a valid origin. A real path segment would silently redirect
            // the token endpoint (e.g. `.../evil/{tenant}/oauth2/v2.0/token`).
            // A bare trailing slash is tolerated for symmetry with the Vertex
            // `resolve_api_base` check. Backslashes are rejected too: the
            // WHATWG URL parser the HTTP client uses normalizes `\` to `/` on
            // http(s) URLs, so `host\evil` injects a path exactly like
            // `host/evil`. `host` has no `?`/`#` here. Audit #434 LOW-1 / #435 (+ #464 audit MEDIUM).
            let after_scheme = host
                .split_once("://")
                .map(|(_, rest)| rest)
