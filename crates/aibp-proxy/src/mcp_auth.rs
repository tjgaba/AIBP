//! Inbound MCP OAuth 2.1 discovery surface (AIBP-Cloud#1143).
//!
//! Makes `/mcp` a spec-compliant OAuth 2.1 resource server per the MCP
//! authorization spec (2025-11-25): an RFC 9728 Protected Resource
//! Metadata document under `/.well-known/oauth-protected-resource`
//! (both the root and the path-insertion `/mcp` form), and RFC 6750
//! `WWW-Authenticate` challenges on `/mcp` auth failures so a standard
//! MCP client can discover the authorization server from a bare 401.
//!
//! The surface is ACTIVE only when the environment's
//! [`McpAuthSettings`] row carries a valid `resource_url` AND at least
//! one enabled JWKS-mode `oidc_providers` row exists. Dormant
//! otherwise: the well-known routes 404 and no challenge header is
//! attached, so every pre-#1143 environment is byte-identical to
//! before. A shared-secret (`hmac_secret`) provider does not count and
//! is never advertised — it names no authorization server a client
//! could obtain a token from. Bearer acceptance on `/mcp` is a separate,
//! shared path and treats both modes alike.
//!
//! The same row carries this environment's anonymous-access settings
//! (AIBP-Cloud#1313), resolved by [`anonymous_entry`] — the two are
//! independent, and either can be configured without the other.
//!
//! Token validation itself is unchanged — `crate::jwt` already enforces
//! signature/`iss`/`exp`/`aud` (inclusion semantics) and maps the
//! identity onto a bound API key. This module only adds the discovery
//! face in front of it.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::Once;

use aibp_core::models::{McpAuthSettings, McpServerAllowlist};
use aibp_core::resource::ResourceEntry;
use aibp_core::AibpSnapshot;
use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::error::AuthChallenge;
use crate::state::ProxyState;

/// The resolved discovery identity of an active environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DiscoveryIdentity {
    /// The canonical `/mcp` resource URI, published verbatim as the PRM
    /// `resource` (never derived from the request Host header).
    pub resource_url: String,
    /// Absolute URL of the path-insertion PRM endpoint, carried in
    /// every challenge's `resource_metadata` attribute. Derived from
    /// `resource_url`'s origin, never from the request.
    pub challenge_url: String,
}

/// Resolve the discovery identity, or `None` while the surface is
/// dormant (no settings row, duplicate settings rows, no enabled
/// provider, or a malformed row).
///
/// A malformed row (unparseable URL, non-http(s) scheme, query or
/// fragment, path ≠ `/mcp`) and a duplicated singleton both keep the
/// surface dormant and log one process-wide warning — never per
/// request. The absent-row state is a legitimate steady state (every
/// pre-#1143 environment) and logs nothing.
pub(crate) fn discovery_identity(snapshot: &AibpSnapshot) -> Option<DiscoveryIdentity> {
    let settings = settings_row(snapshot)?;
    // No resource URL configured: the row exists for its other setting
    // (anonymous access). A legitimate steady state, so it logs nothing
    // — only a URL that IS configured and unusable warns.
    let resource_url = settings.value.resource_url.as_deref()?;

    let Some(identity) = validate_resource_url(resource_url) else {
        static MALFORMED_WARN: Once = Once::new();
        MALFORMED_WARN.call_once(|| {
            tracing::warn!(
                target: "aibp::mcp_auth",
                "mcp_auth_settings.resource_url is not an absolute http(s) URL with path \
                 exactly /mcp and no query or fragment; the OAuth discovery surface \
                 stays dormant",
            );
        });
        return None;
    };

    // Only a JWKS-mode provider counts here: the document's whole job is
    // to name authorization servers, and a shared-secret provider has
    // none. An environment whose only enabled providers verify by shared
    // secret keeps the surface dormant rather than publish an empty
    // `authorization_servers` list. Bearer acceptance on `/mcp` is a
    // separate, shared path and is unaffected.
    if !crate::jwt::any_enabled_jwks_provider(snapshot) {
        return None;
    }
    Some(identity)
}

/// The environment's `mcp_auth_settings` row, shared by both settings it
/// carries (OAuth discovery and anonymous access).
///
/// `None` when there is no row, and — deliberately — when there is more
/// than one.
fn settings_row(snapshot: &AibpSnapshot) -> Option<Arc<ResourceEntry<McpAuthSettings>>> {
    let mut entries = snapshot.mcp_auth_settings.entries();
    if entries.is_empty() {
        return None;
    }
    if entries.len() > 1 {
        // The CP keys the row by the environment id, so a second row can
        // only be a stale/migrated or hand-written key — and no ordering
        // over the ids says which one is current. Picking one would put a
        // coin-flip URI in the PRM `resource` (and in the audience tokens
        // are checked against), and a coin-flip principal and allowlist
        // in front of anonymous access, so fail closed instead: both
        // settings stay dormant until the duplicate is removed.
        //
        // The check belongs here, not in the loader: the watch supervisor
        // applies puts incrementally and never re-runs the full-load path,
        // so a duplicate can appear in a live snapshot without the loader
        // ever seeing both rows together.
        static MULTI_WARN: Once = Once::new();
        MULTI_WARN.call_once(|| {
            tracing::warn!(
                target: "aibp::mcp_auth",
                count = entries.len(),
                "multiple mcp_auth_settings rows in snapshot; both the OAuth \
                 discovery surface and anonymous MCP access stay dormant until \
                 exactly one remains",
            );
        });
        return None;
    }
    Some(entries.remove(0))
}

/// The anonymous principal for a `/mcp` request that carries no
/// credential, or `None` when this entry does not serve anonymous
/// callers.
///
/// Callers must consult this ONLY after establishing that the request
/// offers no credential at all (`crate::auth::credential_offered`): a
/// credential that fails to authenticate is a rejection, never a
/// downgrade to the anonymous principal.
///
/// Every refusal here answers the same way the endpoint would without
/// any anonymous configuration — a plain 401 from the standard auth
/// path — so an anonymous probe cannot tell "not configured" from "not
/// allowed from your network" or "the principal was deleted". The
/// reason is recorded on `aibp_auth_decisions_total` instead, where an
/// operator can see it and a caller cannot.
pub(crate) fn anonymous_entry(
    state: &ProxyState,
    snapshot: &AibpSnapshot,
    parts: &axum::http::request::Parts,
    scope: Option<&str>,
) -> Option<AnonymousEntry> {
    let settings = settings_row(snapshot)?;
    let anon = settings.value.anonymous.as_ref()?;
    if !anon.enabled {
        return None;
    }
    // Entry gate. The aggregated endpoint has no server dimension to key
    // on — `initialize` and `tools/list` name none — so it carries its
    // own opt-in; a scoped entry is served only when its server is
    // listed. An unlisted (or unknown) server answers exactly like a
    // configured-but-unreachable one: 401 before the 404, so the
    // registered set stays invisible to an anonymous prober.
    //
    // The allowlist is read through the one chokepoint that decides
    // between its two spellings, so the gate and the ceiling below can
    // never disagree about which one governs.
    //
    // An allowlist that names nothing closes the aggregated entry too,
    // whatever `aggregate_entry` says: serving it would admit an
    // uncredentialed caller as the principal with no tool to reach, and
    // suppress the `WWW-Authenticate` discovery hint on the way. Only
    // the id spelling can reach that state — `servers` is required and
    // non-empty on both schemas for exactly this reason.
    let allowlist = anon.server_allowlist();
    let entry_allowed = !allowlist.is_empty()
        && match scope {
            Some(server) => {
                allowlist.admits_server(&state.mcp_servers.for_snapshot(snapshot), server)
            }
            None => anon.aggregate_entry,
        };
    if !entry_allowed {
        return None;
    }
    // Source gate. With no credential to check this is the only thing in
    // front of the principal, which is why the schema forces a non-empty
    // list. The address comes from the proxy's real-ip chain, never from
    // a caller-supplied header the gateway does not trust.
    let source_ip = crate::client_ip::source_ip_from_parts(parts, state.real_ip.as_ref());
