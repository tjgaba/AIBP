//! GCP service-account → OAuth2 access token minting + in-process cache.
//!
//! Maps a service-account JSON credential into a short-lived bearer
//! token via the standard JWT-bearer assertion grant flow.
//!
//! First, build a JWT with claims `{iss, scope, aud, iat, exp}` and
//! sign with RS256 using the SA's RSA `private_key`. Then POST
//! `grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer` plus
//! `assertion=<jwt>` to the SA's `token_uri` (typically
//! `https://oauth2.googleapis.com/token`). Parse `{access_token,
//! expires_in}` from the response. Cache keyed by a fingerprint of the
//! whole SA credential, with TTL refresh ~60s before expiry so an
//! in-flight request never lands on an expired token.
//!
//! # References
//!
//! - GCP OAuth2 SA flow:
//!   <https://developers.google.com/identity/protocols/oauth2/service-account#authorizingrequests>
//! - JWT Bearer grant (RFC 7523):
//!   <https://www.rfc-editor.org/rfc/rfc7523>
//! - Standard SA JSON shape: emitted verbatim by
//!   `gcloud iam service-accounts keys create`.

use aibp_gateway::{credential_fingerprint, BridgeError};
use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::RwLock;

/// Default scope for Vertex AI access — same as gcloud + the official
/// python-aiplatform SDK default. Narrower scopes (e.g.
/// `aiplatform.googleapis.com/cloud-platform`) work too but `cloud-
/// platform` is the SA-key default GCP recommends.
const VERTEX_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

/// JWT validity window per Google's docs: 1 hour. The returned token
/// has its OWN TTL (also typically 1h); cache uses that, not this.
const JWT_EXPIRY_SECS: u64 = 3600;

/// Refresh cached tokens at least this many seconds before their
/// reported expiry. Prevents a request from picking up a token that
/// expires while the request is mid-flight.
const TOKEN_REFRESH_SAFETY_MARGIN: Duration = Duration::from_secs(60);

/// Standard GCP service-account JSON key shape — minimum fields
/// needed for minting. Field names match the on-disk JSON
/// `gcloud iam service-accounts keys create` emits; fields we
/// don't consume (`project_id`, `private_key_id`, `client_id`,
/// `auth_uri`, `auth_provider_x509_cert_url`,
/// `client_x509_cert_url`) are omitted from the struct — serde's
/// default deserializer silently ignores them, so the operator
/// can paste the whole SA JSON verbatim without trimming.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ServiceAccountKey {
    /// Discriminator; must equal `"service_account"` for normal SA
    /// keys (vs. `"external_account"` / `"authorized_user"`). We
    /// only support SA keys.
    #[serde(rename = "type")]
    pub typ: String,
    /// PEM-encoded RSA private key. Multi-line in source JSON
    /// (`\n` escapes); jsonwebtoken's `from_rsa_pem` decodes from
    /// the byte slice directly.
    pub private_key: String,
    pub client_email: String,
    pub token_uri: String,
}

impl ServiceAccountKey {
    /// Cheap shape checks at parse time so the operator gets a fast,
    /// actionable error rather than waiting for a JWT-sign failure on
    /// the first chat. We intentionally do NOT attempt PEM parsing
    /// here (that's a heavier operation with its own error class);
    /// the first mint will catch a malformed key with a clear message.
    pub fn validate(&self) -> Result<(), BridgeError> {
        if self.typ != "service_account" {
            return Err(BridgeError::InvalidUpstreamCredentials(format!(
                "vertex service_account_json.type = {:?}, want \"service_account\"",
                self.typ
            )));
        }
        if !self.private_key.starts_with("-----BEGIN") {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "vertex service_account_json.private_key is not PEM-formatted \
                 (expected `-----BEGIN PRIVATE KEY-----` or `-----BEGIN RSA PRIVATE KEY-----`)"
                    .into(),
            ));
        }
        if self.client_email.is_empty() {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "vertex service_account_json.client_email is empty".into(),
            ));
        }
        if self.token_uri.is_empty() {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "vertex service_account_json.token_uri is empty".into(),
            ));
        }
        Ok(())
    }

    /// Token-cache key. Every field of the credential feeds the
    /// fingerprint — add new fields here when the struct grows, or a
    /// rotation that only touches the new field will serve the stale
    /// token for its full TTL.
    fn cache_key(&self) -> String {
        credential_fingerprint(&[
            &self.typ,
            &self.private_key,
            &self.client_email,
            &self.token_uri,
        ])
    }
