//! `OidcProvider` entity — an external identity provider the gateway
//! trusts for inbound JWT authentication, stored in etcd under
//! `oidc_providers/<uuid>`.
//!
//! When at least one enabled provider exists, a request whose bearer
//! token is a JWT (instead of a gateway API key) is authenticated
//! against the provider matching the token's `iss` claim: the token's
//! signature is verified against the provider's JWKS, its registered
//! claims (`exp`, `aud`) and the provider's scope/claim requirements
//! are enforced, and the value of `identity_claim` selects the API key
//! whose `jwt_subject` equals it. The request then proceeds with that
//! key's permissions, rate limits, and budget — external identities
//! never widen access beyond a key an operator explicitly created.
//!
//! A provider verifies in one of two **modes**, derived from the row
//! rather than declared by it:
//!
//! - **JWKS mode** (`hmac_secret` absent) — asymmetric signatures
//!   verified against keys fetched from `jwks_uri` or OIDC discovery.
//!   `issuer` and `audiences` are both mandatory.
//! - **HMAC mode** (`hmac_secret` present) — HS256/HS384/HS512
//!   signatures verified against the shared secret, with no key fetch
//!   and no discovery. `issuer` and `audiences` become optional, and
//!   `jwks_uri` must be absent.
//!
//! The requirements the JSON Schema cannot express — the mode's own
//! field coupling and the secret's length floor — are enforced by
//! [`OidcProvider::validate_semantics`], so a row that breaks them is
//! rejected at load exactly like a schema failure.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::resource::Resource;

/// Minimum length of an HMAC shared secret, in bytes of its UTF-8
/// encoding. RFC 7518 §3.2 requires a key at least as long as the
/// digest of the weakest accepted algorithm (HS256 → 256 bits), and a
/// shorter one weakens every token the provider ever verifies.
pub const HMAC_SECRET_MIN_BYTES: usize = 32;

/// An HMAC shared secret. A plain string on the wire — the stored
/// document, the resources file and the export all carry it as one —
/// with a [`Debug`] that reveals nothing, so a provider row printed in a
/// log, an error or a diagnostic cannot leak the key that authenticates
/// every one of its callers.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HmacSecret(String);

impl HmacSecret {
    /// The secret's raw bytes — the HMAC key exactly as configured, with
    /// no base64 decoding and no derivation.
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    /// Length of the key material in bytes.
    pub fn len_bytes(&self) -> usize {
        self.0.len()
    }
}

impl From<String> for HmacSecret {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl std::fmt::Debug for HmacSecret {
    /// Never renders the secret. `Debug` is what `#[derive(Debug)]` on
    /// the enclosing resource, `tracing`'s `?` sigil and most error
    /// formatting reach for, so redacting here covers every one of them
    /// at once.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HmacSecret(<redacted>)")
    }
}

impl schemars::JsonSchema for HmacSecret {
    fn schema_name() -> String {
        "HmacSecret".to_string()
    }

    /// Inlined rather than referenced: the field is a plain string on
    /// the contract, and a `$ref` would hide that behind a definition
    /// and swallow the field's own description.
    fn is_referenceable() -> bool {
        false
    }

    fn json_schema(generator: &mut schemars::gen::SchemaGenerator) -> schemars::schema::Schema {
        // A plain non-empty string on the contract. The byte floor is
        // NOT expressed here on purpose: JSON Schema's `minLength`
        // counts characters, and the floor is a count of UTF-8 bytes —
        // the two disagree for any non-ASCII secret, in both directions.
        // `validate_semantics` owns it instead.
        let mut schema = <String as schemars::JsonSchema>::json_schema(generator).into_object();
        schema.string().min_length = Some(1);
        schema.into()
    }
}

/// Expected value(s) for one bound claim: a single string, or a list
/// matched as any-of.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum BoundClaimExpect {
    /// The claim must equal (or, for array claims, contain) this value.
    One(String),
    /// The claim must equal (or, for array claims, contain) at least one
    /// of these values.
    #[schemars(length(min = 1))]
    Any(Vec<String>),
}

impl BoundClaimExpect {
    /// Iterate the accepted values regardless of form.
    pub fn accepted(&self) -> impl Iterator<Item = &str> {
        match self {
            BoundClaimExpect::One(v) => std::slice::from_ref(v).iter().map(String::as_str),
            BoundClaimExpect::Any(vs) => vs.as_slice().iter().map(String::as_str),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OidcProvider {
    /// Human-readable provider name, unique within the environment
    /// (e.g. `"corp-keycloak"`).
    #[schemars(length(min = 1))]
    pub name: String,

    /// Expected `iss` claim, compared byte-for-byte against the token's
    /// issuer. A JWT carrying this issuer is verified against this
    /// provider and no other. Required unless `hmac_secret` is set;
    /// when a shared-secret provider omits it, the token's `iss` claim
    /// is not consulted at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub issuer: Option<String>,

    /// Accepted `aud` values. The token's audience (a string or an
    /// array) must contain at least one of these. Required unless
    /// `hmac_secret` is set; when a shared-secret provider omits it,
    /// the `aud` claim is ignored.
    ///
    /// An empty list means exactly what omitting the field means — it
    /// carries no `minItems`, deliberately. The runtime reads "no
    /// accepted audiences" off `is_empty()`, so a schema that rejected
    /// `[]` would make the two planes disagree about what an empty list
    /// means and kill the whole row over a projection that spelled
    /// "unset" the other way. What stays rejected is a JWKS provider
    /// with no audiences at all, which `validate_semantics` owns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audiences: Vec<String>,

    /// JWKS endpoint URL the signing keys are fetched from. When
    /// omitted, the endpoint is resolved once from the issuer's OIDC
    /// discovery document (`<issuer>/.well-known/openid-configuration`)
    /// and cached. Must be absent when `hmac_secret` is set — a
    /// shared-secret provider fetches no keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub jwks_uri: Option<String>,

    /// Shared secret for HMAC-signed tokens, whose presence selects
    /// HMAC verification for this provider. Its UTF-8 bytes are the
    /// HMAC key as-is — nothing is base64-decoded or derived — and it
    /// must be at least 32 bytes long. Tokens are then accepted only
    /// under `HS256`, `HS384` or `HS512`, no signing keys are fetched,
    /// and `issuer` / `audiences` become optional. Omit it for a
    /// standard OIDC provider whose tokens are verified against a JWKS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
