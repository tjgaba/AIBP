//! Bearer-token authentication for the proxy surface.
//!
//! The extractor [`AuthenticatedKey`] reads the caller's gateway credential
//! from the request headers ([`header_credential`] has the precedence),
//! looks the key up in the current `AibpSnapshot`, and yields the
//! matching `ApiKey` entity. Handlers take `AuthenticatedKey` as an
//! argument — if parsing or lookup fails the request is short-circuited
//! with a 401 envelope before the handler runs.

use aibp_core::resource::ResourceEntry;
use aibp_core::ApiKey;
use axum::extract::{FromRef, FromRequestParts};
use axum::http::request::Parts;
use std::sync::Arc;

use crate::error::ProxyError;
use crate::state::ProxyState;

#[derive(Debug, Clone)]
pub struct AuthenticatedKey {
    pub entry: Arc<ResourceEntry<ApiKey>>,
    /// The external identity behind this request when it authenticated
    /// with a JWT instead of the key's plaintext; `None` on the API-key
    /// path. Carried for usage attribution — the resolved key alone
    /// cannot name the subject once claim mappings let many identities
    /// share one key (AIBP-Cloud#564).
    pub jwt: Option<Arc<JwtIdentity>>,
    /// `true` when the principal came from an entry's anonymous
    /// configuration instead of a credential the caller presented —
    /// the MCP anonymous entries (AIBP-Cloud#1313) and passthrough
    /// routes in `auth_mode: anonymous`.
    ///
    /// `entry` names the principal either way; this says whether the
    /// caller PROVED it, which `entry` alone cannot tell once a key
    /// doubles as an anonymous principal. A handler that sets it must
    /// also stamp `UsageEvent::auth_type` (see
    /// `usage_attr::apply_auth_type`), or anonymous traffic becomes
    /// indistinguishable from the key's own in the usage record.
    pub anonymous: bool,
    /// The team and member documents the key's `team_id` / `user_id`
    /// name, resolved against the snapshot the request authenticated on.
    /// Read through [`AuthenticatedKey::team_name`] and
    /// [`AuthenticatedKey::user_name`], never off the key directly — the
    /// key's own `user_name` is only the fallback.
    pub owner: aibp_core::KeyOwnerNames,
    /// The request's effective cost-attribution tags, resolved from the key
    /// and its `owner` rows ([`aibp_core::KeyOwnerNames::effective_tags`]).
    /// Read by the `tag:` rate-limit policy dimensions and stamped on every
    /// usage event through [`AuthenticatedKey::caller`].
    pub tags: Arc<aibp_core::Tags>,
}

/// The principal's effective tags, published beside its owner names so
/// `ClientContext` reuses them instead of resolving them again.
#[derive(Clone)]
pub(crate) struct EffectiveTags(pub(crate) Arc<aibp_core::Tags>);

/// The verified JWT identity a request authenticated as.
pub struct JwtIdentity {
    /// Value of the trust provider's identity claim (`sub` by default).
    pub subject: String,
    /// Name of the OIDC provider that verified the token.
    pub provider: String,
    /// Name of the claim mapping that selected the API key, or `None`
    /// when the subject was bound to the key directly via `jwt_subject`.
    pub claim_mapping: Option<String>,
    /// The bearer token itself, exactly as the trust provider verified it —
    /// what an `oauth2_token_exchange` MCP server exchanges on the caller's
    /// behalf. Never printed.
    pub(crate) token: Arc<str>,
}

impl JwtIdentity {
    pub fn new(
        subject: String,
        provider: String,
        claim_mapping: Option<String>,
        token: Arc<str>,
    ) -> Self {
        Self {
            subject,
            provider,
            claim_mapping,
            token,
        }
    }
}

/// Hand-written so this type keeps a single, reviewed print shape: it is
/// carried on the request extensions through every handler, and a derived
/// form would follow whatever fields it grows next.
impl std::fmt::Debug for JwtIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JwtIdentity")
            .field("subject", &self.subject)
            .field("provider", &self.provider)
            .field("claim_mapping", &self.claim_mapping)
            .finish()
    }
}

/// Per-request context carried onto an authentication denial's
/// `aibp::auth` log line, beside the access-log line the extractor writes
/// for the same request (see [`emit_denial_access_log`]).
#[derive(Clone, Copy)]
pub(crate) struct DenialContext<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub request_id: &'a str,
    pub source_ip: LazySourceIp<'a>,
}

/// Source IP for denial logs, resolved only when a denial actually logs
/// it. The successful-auth path has no consumer for it, so it never pays
/// the forwarded-header scan + IP formatting — `ClientContext` resolves
/// the same value once for the handlers instead.
#[derive(Clone, Copy)]
pub(crate) enum LazySourceIp<'a> {
    /// Resolve from the request parts + real-ip config on first use.
    Deferred(
        &'a axum::http::request::Parts,
        &'a crate::client_ip::ResolvedRealIp,
    ),
    /// Already resolved by the caller (WebSocket subprotocol auth, which
    /// has a `ClientContext` in hand).
    Ready(&'a str),
}

impl LazySourceIp<'_> {
    pub(crate) fn resolve(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Deferred(parts, cfg) => {
                std::borrow::Cow::Owned(crate::client_ip::source_ip_from_parts(parts, cfg))
            }
            Self::Ready(s) => std::borrow::Cow::Borrowed(s),
        }
    }
}

impl AuthenticatedKey {
    /// A principal resolved from `snapshot`, with its owner names read
    /// from the same snapshot.
    pub(crate) fn new(
        snapshot: &aibp_core::AibpSnapshot,
        entry: Arc<ResourceEntry<ApiKey>>,
        jwt: Option<Arc<JwtIdentity>>,
        anonymous: bool,
    ) -> Self {
        let owner = aibp_core::KeyOwnerNames::resolve(snapshot, &entry.value);
        Self {
            tags: Arc::new(owner.effective_tags(&entry.value)),
            owner,
            entry,
            jwt,
            anonymous,
        }
    }

    pub fn key(&self) -> &ApiKey {
        &self.entry.value
    }

    /// Publish the principal to the request's extensions, where
    /// `ClientContext` reads the key, its resolved owner names and tags.
    pub(crate) fn publish(&self, parts: &mut Parts) {
        parts.extensions.insert(self.entry.clone());
        parts.extensions.insert(self.owner.clone());
        parts
            .extensions
            .insert(EffectiveTags(Arc::clone(&self.tags)));
    }

    /// The key's display name, for the `api_key_name` metric label.
    pub(crate) fn api_key_name(&self) -> Option<&str> {
        self.key().telemetry_name()
    }

    /// See [`aibp_core::KeyOwnerNames::team_name`].
    pub(crate) fn team_name(&self) -> Option<&str> {
        self.owner.team_name()
    }

    /// See [`aibp_core::KeyOwnerNames::user_name`].
    pub(crate) fn user_name(&self) -> Option<&str> {
        self.owner.user_name(self.key())
    }

    /// The caller identity a usage event is attributed to, resolved from
    /// the same owner rows as [`Self::user_name`].
    pub(crate) fn caller(&self) -> aibp_gateway::CallerIdentity {
        aibp_gateway::CallerIdentity::from_entry(&self.entry, &self.owner, Arc::clone(&self.tags))
    }
}

#[axum::async_trait]
impl<S> FromRequestParts<S> for AuthenticatedKey
where
    S: Send + Sync,
    ProxyState: FromRef<S>,
{
    type Rejection = ProxyError;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        let started = std::time::Instant::now();
        let result = extract_authenticated_key(parts, state).await;
        if let Err(err) = &result {
            emit_denial_access_log(parts, started, err);
            record_denial_metrics(&ProxyState::from_ref(state), parts, started, err);
        }
        result
    }
}

/// Count a request the extractor refused in the request families, as every
/// other refusal is: without it a 401 / 403 on a typed route existed in the
/// access log and nowhere in `aibp_proxy_*` / `aibp_llm_*`.
fn record_denial_metrics(
    state: &ProxyState,
    parts: &Parts,
    started: std::time::Instant,
    err: &ProxyError,
) {
    crate::request_metrics::record_undispatched(
        state,
        // The raw path is caller-controlled; only the route template may
        // become a label (#451).
        crate::normalize_endpoint_label(parts.uri.path()),
        crate::request_metrics::Caller::unattributed(None),
        crate::request_metrics::Upstream {
            provider: crate::request_metrics::UNKNOWN,
