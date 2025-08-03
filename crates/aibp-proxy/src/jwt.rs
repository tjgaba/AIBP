//! Inbound OIDC/JWT authentication (AIBP-Cloud#1080, #1081).
//!
//! When the environment has at least one enabled [`OidcProvider`], a bearer
//! token that is a JWT is authenticated here instead of the API-key hash
//! lookup: a trust provider is selected, the signature is verified against
//! that provider's key material, the registered claims (`exp` required,
//! `aud` against the provider's accepted audiences, `nbf` when present)
//! and the provider's `required_scopes` / `bound_claims` are enforced, and
//! the value of the provider's `identity_claim` selects the API key whose
//! `jwt_subject` equals it. The request then proceeds as that key — its
//! `allowed_models`, rate limits, budget, and usage attribution all apply
//! unchanged.
//!
//! A provider verifies in one of two modes, derived from the row rather
//! than declared by it (`OidcProvider::hmac_secret`):
//!
//! - **JWKS mode** — asymmetric signatures verified against keys fetched
//!   from `jwks_uri` or resolved through OIDC discovery, cached, with a
//!   rate-limited refresh when an unknown `kid` appears so key rotation
//!   needs no restart. `issuer` and `audiences` are mandatory.
//! - **HMAC mode** — `HS256`/`HS384`/`HS512` verified against the
//!   provider's shared secret. Nothing is fetched. `issuer` and
//!   `audiences` are optional: set, each is enforced exactly as in JWKS
//!   mode; unset, the corresponding claim is not consulted.
//!
//! Provider selection:
//!
//! 1. A token whose `iss` equals an enabled provider's `issuer` is
//!    verified against **that provider and no other** — a mode or
//!    algorithm mismatch there is a denial, never a fallback.
//! 2. Otherwise (no `iss`, or one matching nothing) the candidates are
//!    the enabled HMAC-mode providers that declare no `issuer`, every
//!    one of them, tried in a deterministic order; the first whose
//!    verification succeeds wins. JWKS-mode providers are never trial
//!    candidates — every one of them pins an issuer.
//!
//! Design invariants:
//!
//! - **No fallback**: once a token is JWT-shaped and JWT auth is enabled,
//!   a validation failure is final — it is never retried as an API key.
//! - **Issuer allow-list**: a JWT whose `iss` names a trust provider is
//!   bound to it; one that names none reaches only the issuer-less
//!   shared-secret providers, and nothing else is a catch-all.
//! - **Default deny**: `exp` is required on every token, as are `iss` and
//!   `aud` wherever the selected provider pins them; a missing identity
//!   claim or an unmapped identity is a rejection, never an anonymous
//!   pass.
//! - **The signature family is pinned per provider**: a JWKS-mode
//!   provider accepts only [`ALLOWED_ALGS`] and an HMAC-mode one only
//!   [`HMAC_ALGS`], checked against the JOSE header before any key
//!   material is built. A public JWKS can therefore never be confused
//!   into acting as a shared secret, and a shared secret can never be
//!   presented as a public key.
//! - Every decision (allow and deny, API-key and JWT path alike) is
//!   recorded on the `aibp_auth_decisions_total` metric, and denials are
//!   logged under `target: "aibp::auth"` with the detailed reason class —
//!   neither the raw token nor a provider's shared secret is ever logged.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use aibp_core::models::{BoundClaimExpect, ClaimMapping, ClaimMatch, ClaimMatchOp, OidcProvider};
use aibp_core::resource::ResourceEntry;
use aibp_core::{AibpSnapshot, ApiKey};
use base64::Engine;
use jsonwebtoken::jwk::JwkSet;
use jsonwebtoken::{Algorithm, DecodingKey, Validation};

use crate::auth::{AuthenticatedKey, JwtIdentity};
use crate::error::ProxyError;
use crate::state::ProxyState;

/// How long a fetched JWKS (and a discovery-resolved JWKS URL) stays fresh.
const JWKS_TTL: Duration = Duration::from_secs(600);

/// Minimum interval between fetches for one JWKS URL outside the TTL
/// schedule — bounds both the unknown-`kid` refresh (a token signed by a
/// just-rotated key triggers at most one refetch per interval, so rotation
/// is picked up within a second while a stream of garbage `kid`s cannot
/// flood the identity provider) and retries after a failed fetch.
const JWKS_REFRESH_MIN_INTERVAL: Duration = Duration::from_secs(1);

/// Per-request deadline for JWKS / discovery fetches.
const JWKS_FETCH_TIMEOUT: Duration = Duration::from_secs(5);

/// Cap on a JWKS / discovery response body. A real JWKS is a few KB; the
/// cap keeps a misconfigured URL (pointing at some arbitrary endpoint)
/// from ballooning memory.
const JWKS_MAX_BYTES: usize = 512 * 1024;

/// Verification algorithms accepted on inbound JWTs: the asymmetric
/// families only. HMAC is deliberately excluded — accepting it would let
/// a public JWKS double as a shared signing secret (algorithm-confusion).
const ALLOWED_ALGS: [Algorithm; 9] = [
    Algorithm::RS256,
    Algorithm::RS384,
    Algorithm::RS512,
    Algorithm::PS256,
    Algorithm::PS384,
    Algorithm::PS512,
    Algorithm::ES256,
    Algorithm::ES384,
    Algorithm::EdDSA,
];

/// Verification algorithms accepted by an HMAC-mode provider: the
/// shared-secret families only, mirroring [`ALLOWED_ALGS`]. The two
/// lists are disjoint, and which one applies is decided by the selected
/// provider before any key material exists — that is what makes
/// algorithm confusion structurally impossible rather than merely
/// checked.
const HMAC_ALGS: [Algorithm; 3] = [Algorithm::HS256, Algorithm::HS384, Algorithm::HS512];

/// Upper bound on a bearer we will treat as a JWT. A real IdP token is a
/// few KB; the cap stops a several-hundred-KB `Authorization` header from
/// driving the base64/JSON work (done up to three times per request)
/// before anything is verified.
const MAX_JWT_BYTES: usize = 16 * 1024;

/// True when the bearer has the structural shape of a JWT: within the
/// size cap, three non-empty dot-separated segments whose first segment
/// base64url-decodes to a JSON object carrying `alg` (a JOSE header). The
/// header check keeps custom-imported API keys that merely contain dots
/// on the API-key path.
pub(crate) fn looks_like_jwt(token: &str) -> bool {
    if token.len() > MAX_JWT_BYTES {
        return false;
    }
    // Exactly three non-empty segments — checked on the iterator so the
    // per-request path allocates nothing.
    let mut parts = token.splitn(4, '.');
    let (Some(header), Some(payload), Some(sig), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    if header.is_empty() || payload.is_empty() || sig.is_empty() {
        return false;
    }
    matches!(b64url_json(header), Some(v) if v.get("alg").is_some())
}

/// True when the snapshot has at least one enabled trust provider — the
/// gate for entering the JWT path at all. O(1) on deployments with no
/// providers configured (the common case).
pub(crate) fn any_enabled_provider(snapshot: &AibpSnapshot) -> bool {
    !snapshot.oidc_providers.is_empty() && snapshot.oidc_providers.any(|e| e.value.enabled)
}

/// True when the snapshot has at least one enabled provider that
/// verifies against a fetched key set — the gate for the OAuth
/// protected-resource surface, which exists to name authorization
/// servers a client can go and get a token from. A shared-secret
/// provider has none to name: its callers are issued their tokens out
/// of band, so it is not advertised and cannot on its own bring the
/// discovery surface up.
pub(crate) fn any_enabled_jwks_provider(snapshot: &AibpSnapshot) -> bool {
    !snapshot.oidc_providers.is_empty()
        && snapshot
            .oidc_providers
            .any(|e| e.value.enabled && e.value.is_jwks_mode())
}

fn b64url_json(segment: &str) -> Option<serde_json::Value> {
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(segment)
        .ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Unverified peek at the payload's `iss`, used only to select the trust
/// provider. The selected provider's issuer is then pinned in the real
/// validation, so a forged `iss` still has to survive signature and
/// issuer verification against that provider's keys.
fn unverified_issuer(token: &str) -> Option<String> {
    let payload = token.split('.').nth(1)?;
    b64url_json(payload)?
        .get("iss")?
        .as_str()
        .map(str::to_string)
}

/// Which enabled provider an `iss` selects.
///
/// [`Ambiguous`](ProviderMatch::Ambiguous) is deliberately NOT the same
/// answer as [`None`](ProviderMatch::None): an ambiguous issuer is one a
/// provider DOES claim, so it must fail closed rather than fall through
/// to the issuer-less shared-secret candidates, which would hand the
/// request to a provider whose policy the token was never meant to be
/// judged by.
enum ProviderMatch {
    /// Exactly one enabled provider claims this issuer.
    One(Arc<ResourceEntry<OidcProvider>>),
    /// No enabled provider claims it.
    None,
    /// Two or more do.
    Ambiguous,
}

/// The enabled provider matching `iss`. Fails closed on ambiguity: if
/// two enabled providers claim the same issuer their audience/scope/
/// claim policies differ, so silently picking one would apply the wrong
/// policy — the request is denied instead. The control plane enforces
/// per-environment issuer uniqueness and the file loader rejects
/// duplicates, so this only guards a transient etcd race or a CP bug.
fn provider_for_issuer(snapshot: &AibpSnapshot, iss: &str) -> ProviderMatch {
    let (found, ambiguous) = snapshot
        .oidc_providers
        .find_unique_by(|e| e.value.enabled && e.value.issuer.as_deref() == Some(iss));
    if ambiguous {
        tracing::warn!(
            target: "aibp::auth",
            issuer = %clip(iss),
            "two enabled OIDC providers claim this issuer; failing closed — \
             their policies differ and neither can be chosen unambiguously",
        );
        return ProviderMatch::Ambiguous;
    }
    match found {
        Some(entry) => ProviderMatch::One(entry),
        None => ProviderMatch::None,
    }
}

/// Every enabled HMAC-mode provider that pins no `issuer`, in a total
/// order (`name`, then id) so the same token resolves the same provider
/// on every replica and across snapshot updates.
///
/// The list is not capped. How many providers a token is tried against
/// is set by the operator, not by the caller, and one HMAC verification
/// costs tens of microseconds at the [`MAX_JWT_BYTES`] token cap — so
/// the trial is N times that — whereas dropping the tail would leave a
/// provider that loads, reports accepted, and authenticates nobody.
///
/// These are the only providers a token whose `iss` names nothing can
/// reach. A JWKS-mode provider is never here — `issuer` is mandatory in
/// that mode, so one always selects by issuer — and neither is an HMAC
/// provider that pinned an issuer: pinning one is a statement that only
/// tokens carrying it belong to this provider.
///
/// Two issuer-less providers holding the SAME secret are
/// indistinguishable by construction — nothing in the token says which
/// one minted it — so every such token binds to whichever sorts first,
/// and the other's `required_scopes` / `bound_claims` / key bindings
/// never apply. Give each provider its own secret, or pin an issuer.
fn issuerless_hmac_providers(snapshot: &AibpSnapshot) -> Vec<Arc<ResourceEntry<OidcProvider>>> {
    let mut candidates: Vec<_> = snapshot
        .oidc_providers
        .entries()
        .into_iter()
        .filter(|e| e.value.enabled && e.value.issuer.is_none() && e.value.hmac_secret().is_some())
        .collect();
    candidates.sort_by(|a, b| {
        (a.value.name.as_str(), a.id.as_str()).cmp(&(b.value.name.as_str(), b.id.as_str()))
    });
    candidates
}

/// The failure reported when no trial candidate accepted a token.
///
/// A candidate that does not hold the token's key fails on the
/// SIGNATURE, and it fails that way for every token — so that reason
/// says nothing about the token itself and must not shadow the one
/// candidate that did verify it and then rejected a claim. Keeping the
/// first signature-class failure only as a fallback is what stops an
/// expired token reading as `jwt_invalid` (and an SDK's refresh branch
/// never firing) purely because some other provider sorts first.
#[derive(Default)]
struct TrialFailure {
    /// First failure from a candidate whose signature check passed.
    claim: Option<(&'static str, ProxyError)>,
    /// First failure of any kind, in candidate order.
    any: Option<(&'static str, ProxyError)>,
}

impl TrialFailure {
    fn record(&mut self, failure: (&'static str, ProxyError)) {
        // These two are the reasons a candidate rejects a token it was
        // never holding the key for; everything else means the signature
        // verified and a claim did not.
        let signature_class = matches!(failure.0, "jwt_bad_signature" | "jwt_alg_not_allowed");
        if !signature_class && self.claim.is_none() {
            self.claim = Some(failure);
        } else if self.any.is_none() {
            self.any = Some(failure);
        }
    }

    fn into_reported(self) -> Option<(&'static str, ProxyError)> {
        self.claim.or(self.any)
    }
}

/// Verify a token's signature and registered claims against one
/// provider, in whichever mode that provider is configured for.
///
/// The algorithm check comes first and is per mode, so the key material
/// built afterwards can only ever be of the family the header already
/// named — a JWKS is never handed to an HMAC verifier, and a shared
/// secret is never handed to an asymmetric one.
async fn verify_against_provider(
    prov: &OidcProvider,
    token: &str,
    header: &jsonwebtoken::Header,
) -> Result<serde_json::Value, (&'static str, ProxyError)> {
    let Some(secret) = prov.hmac_secret() else {
        return verify_against_jwks(prov, token, header).await;
    };
    if !HMAC_ALGS.contains(&header.alg) {
        return Err(("jwt_alg_not_allowed", ProxyError::JwtInvalid));
    }
    // One secret per provider, so no `kid` is consulted: a shared-secret
    // provider has exactly one key and a token naming some other one is
    // simply verified against the secret and fails on the signature.
    let key = DecodingKey::from_secret(secret.as_bytes());
    validate_with_keys(token, header.alg, prov, std::slice::from_ref(&key))
}

/// The JWKS-mode half of [`verify_against_provider`]: resolve the key
/// endpoint, fetch the key set (cached, with one rate-limited refresh
/// for an unknown `kid`), and verify against the candidate keys.
async fn verify_against_jwks(
    prov: &OidcProvider,
    token: &str,
    header: &jsonwebtoken::Header,
) -> Result<serde_json::Value, (&'static str, ProxyError)> {
    if !ALLOWED_ALGS.contains(&header.alg) {
        return Err(("jwt_alg_not_allowed", ProxyError::JwtInvalid));
    }
    let kid = header.kid.as_deref();
    let jwks_url = match resolve_jwks_url(prov).await {
        Ok(u) => u,
        Err(e) => {
            tracing::warn!(
                target: "aibp::auth",
                provider = %prov.name,
                error = %e,
                "cannot resolve the trust provider's JWKS endpoint",
            );
            return Err(("jwks_unavailable", ProxyError::JwksUnavailable));
        }
    };
    let jwks = match get_jwks(&jwks_url).await {
        Ok(j) => j,
        Err(e) => {
            tracing::warn!(
                target: "aibp::auth",
                provider = %prov.name,
                error = %e,
                "cannot fetch the trust provider's JWKS",
            );
            return Err(("jwks_unavailable", ProxyError::JwksUnavailable));
        }
    };

    let mut candidates = candidate_keys(&jwks, kid, header.alg);
    if candidates.is_empty() {
        // Unknown (or absent-yet-unmatched) kid: the identity provider may
        // have just rotated its keys — refetch once, rate-limited.
        if let Some(fresh) = refresh_jwks_rate_limited(&jwks_url).await {
            candidates = candidate_keys(&fresh, kid, header.alg);
        }
    }
    if candidates.is_empty() {
        return Err(("jwt_unknown_kid", ProxyError::JwtInvalid));
    }
    validate_with_keys(token, header.alg, prov, &candidates)
}

/// The API key bound to `subject` **as asserted by `provider_name`**,
/// plus whether the binding was ambiguous. A key whose `jwt_provider`
/// names a different trust provider is never a candidate: subjects are
/// namespaced by the provider that vouched for them, so a second
/// trusted provider cannot mint a token impersonating the first
/// provider's identity of the same name. Ambiguity (two keys sharing
/// one binding) is surfaced to the caller so it can fail closed rather
/// than fall through to the claim mappings — the CP enforces
/// `(jwt_provider, jwt_subject)` uniqueness and the file loader rejects
/// duplicates, so this only guards a transient race.
fn key_for_subject(
    index: &crate::jwt_index::LiveJwtBindings,
    snapshot: &AibpSnapshot,
    provider_name: &str,
    subject: &str,
) -> (Option<Arc<ResourceEntry<ApiKey>>>, bool) {
    let (found, ambiguous) = index.resolve(&snapshot.apikeys, provider_name, subject);
    // Ambiguity is not logged here: the caller's `deny` site carries the
    // full request context (issuer, subject, route, source ip) in one line.
    (found, ambiguous)
}

/// The highest-priority enabled claim mapping for `provider_name` whose
/// conditions all hold against the verified claims. Candidates are
/// ordered by `(priority, name, id)` — a total order, so evaluation is
/// deterministic across replicas and across snapshot updates even if a
/// control-plane bug ever produced duplicate names — and the same token
/// always resolves the same mapping.
fn matching_claim_mapping(
    snapshot: &AibpSnapshot,
    provider_name: &str,
    claims: &serde_json::Value,
) -> Option<Arc<ResourceEntry<ClaimMapping>>> {
    let mut candidates: Vec<_> = snapshot
        .claim_mappings
        .entries()
        .into_iter()
        .filter(|e| e.value.enabled && e.value.jwt_provider == provider_name)
        .collect();
    candidates.sort_by(|a, b| {
        (a.value.priority, a.value.name.as_str(), a.id.as_str()).cmp(&(
            b.value.priority,
            b.value.name.as_str(),
            b.id.as_str(),
        ))
    });
    candidates
        .into_iter()
        .find(|e| e.value.match_.iter().all(|m| claim_match_holds(claims, m)))
}

/// Whether one claim condition holds. A missing claim, or a claim whose
/// JSON type does not fit the operator, never matches (default deny):
/// `exact` requires a string claim equal to one of the accepted values,
/// `contains` an array of strings containing one of them.
fn claim_match_holds(claims: &serde_json::Value, m: &ClaimMatch) -> bool {
    let Some(actual) = nested_claim(claims, &m.claim) else {
        return false;
    };
    match m.op {
        ClaimMatchOp::Exact => actual
            .as_str()
            .is_some_and(|s| m.values.iter().any(|v| v == s)),
        ClaimMatchOp::Contains => actual.as_array().is_some_and(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str())
                .any(|s| m.values.iter().any(|v| v == s))
        }),
    }
}

/// Authenticate a JWT-shaped bearer. Called from the auth choke point
/// once [`looks_like_jwt`] and [`any_enabled_provider`] both hold, with
/// the snapshot the gate already loaded (avoids a second atomic load;
/// any change between them fails closed to `jwt_untrusted_issuer`).
pub(crate) async fn authenticate_jwt(
    state: &ProxyState,
    snapshot: &AibpSnapshot,
    token: &str,
    ctx: crate::auth::DenialContext<'_>,
) -> Result<AuthenticatedKey, ProxyError> {
    let d = Denier {
        state,
        ctx,
        issuer_matched: true,
    };
    let header = match jsonwebtoken::decode_header(token) {
        Ok(h) => h,
        Err(_) => {
            return Err(deny(
                d,
                "jwt_malformed",
                "",
                None,
                None,
                None,
                ProxyError::JwtInvalid,
            ))
        }
    };
    let kid = header.kid.clone();
    let iss = unverified_issuer(token);
    let logged_iss = iss.clone().unwrap_or_default();

    // ── Provider selection + signature + registered claims ───────────
    // An `iss` that names a trust provider binds the token to it and to
    // nothing else, whichever mode that provider is in: falling through
    // to another provider after a mode or algorithm mismatch is exactly
    // the confusion this path exists to prevent.
    let (provider, claims) = match iss
        .as_deref()
        .map_or(ProviderMatch::None, |i| provider_for_issuer(snapshot, i))
    {
        ProviderMatch::One(provider) => {
            match verify_against_provider(&provider.value, token, &header).await {
                Ok(claims) => (provider, claims),
                Err((reason, err)) => {
                    return Err(deny(
                        d,
                        reason,
