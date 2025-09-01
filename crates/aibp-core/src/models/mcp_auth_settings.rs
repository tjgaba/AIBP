//! `McpAuthSettings` entity — how the environment authenticates callers
//! of `/mcp`, stored in etcd under `mcp_auth_settings/<uuid>` (the
//! control plane keys the singleton row by the environment id).
//!
//! Two independent settings live here, both optional and both off
//! without the row:
//!
//! - `resource_url` activates the `/mcp` OAuth 2.1 resource-server
//!   discovery surface (AIBP-Cloud#1143) when at least one enabled
//!   [`OidcProvider`](super::oidc_provider::OidcProvider) also exists:
//!   the RFC 9728 Protected Resource Metadata document is served under
//!   `/.well-known/oauth-protected-resource`, and `/mcp` auth failures
//!   carry a `WWW-Authenticate` challenge pointing at it.
//! - `anonymous` lets callers that present NO credential at all reach
//!   named MCP entries as a bound API-key principal (AIBP-Cloud#1313).
//!   An invalid, expired or disabled credential is still rejected —
//!   anonymous is the no-credential path, never a downgrade.
//!
//! Both are absent by default, so an environment without the row keeps
//! the pre-#1143 behavior byte for byte: every `/mcp` request needs a
//! valid gateway credential and no discovery surface is published.
//!
//! At most one row exists per environment. The declarative resources
//! file rejects a document carrying more than one entry at load, and the
//! runtime resolvers fail closed if a duplicate reaches a live snapshot
//! anyway (a stale etcd key), rather than picking one by id order.

use serde::{Deserialize, Serialize};

use super::mcp_ref::McpServerIndex;
use crate::resource::Resource;

// No `deny_unknown_fields`: since issue #871 strictness lives in the
// schema layer, not the structs. The strict write schema closes the
// root while the lenient read schema does not, which is what lets the
// etcd loader report a row carrying a newer cp-api field as partially
// compatible instead of dropping it.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpAuthSettings {
    /// Canonical URI of this environment's `/mcp` endpoint, e.g.
    /// `https://gw.example.com/mcp`. Published verbatim as the PRM
    /// document's `resource` (never derived from the request Host
    /// header) and the value the trust providers' `audiences` must
    /// include for OAuth-for-MCP tokens to validate. The URL path must
    /// be exactly `/mcp` — the gateway's fixed MCP route. Unset leaves
    /// the OAuth discovery surface dormant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub resource_url: Option<String>,

    /// Anonymous access to named `/mcp` entries. Unset (the default)
    /// means every `/mcp` request needs a valid gateway credential.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anonymous: Option<McpAnonymousAccess>,

    /// etcd-key uuid. Filled by the loader and never included in the
    /// JSON payload.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

/// Anonymous access configuration for this environment's `/mcp`
/// entries.
///
/// A request that carries NO gateway credential and arrives from
/// `source_cidrs` runs as the `api_key_id` principal: its MCP tool
/// grant, rate limits, budget, guardrails and usage attribution all
/// apply, so anonymous traffic stays governable instead of bypassing
/// the pipeline. A request carrying a credential is authenticated
/// normally and a bad one is rejected — never downgraded to anonymous.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpAnonymousAccess {
    /// Whether anonymous access is served. `false` keeps the
    /// configuration but closes the door, so an operator can suspend it
    /// without losing the principal and allowlists.
    #[serde(default = "default_enabled")]
    pub enabled: bool,

    /// The API key anonymous traffic runs as. Everything keyed on a
    /// principal — MCP tool ACL, per-server and per-key rate limits,
    /// budget, guardrail scopes, usage events — resolves through this
    /// key, which is why anonymous callers stay attributable. The key
    /// must carry an explicit MCP grant: a key left on `inherit` would
    /// pick up the environment-default policy, so an `all` default
    /// would silently hand every registered tool to anonymous callers
    /// (the control plane rejects that at write time).
    #[schemars(length(min = 1))]
    pub api_key_id: String,

    /// Client source CIDRs allowed to enter anonymously. Required and
    /// non-empty: with no credential to check, network reachability is
    /// the only gate in front of the principal. Matched against the
    /// source IP the proxy's real-ip chain resolves, never against a
    /// caller-supplied header value.
    #[schemars(length(min = 1))]
    pub source_cidrs: Vec<String>,

    /// Registered MCP server names anonymous callers may reach.
    ///
    /// This is the anonymous principal's CEILING, not merely the list of
    /// scoped entries to open: the listed servers' tools are
    /// intersected with the key's own grant on BOTH entries. Without
    /// that, a key whose grant is wider than the list would let an
    /// anonymous caller reach an unlisted server's tools through the
    /// aggregated endpoint by naming `<server>__<tool>` directly —
    /// `/mcp/{server}` closed, aggregated `/mcp` open.
    ///
    /// Required and non-empty, because an empty ceiling admits no tool
    /// on either entry: an anonymous block listing no server could
    /// never serve a useful request, including through
    /// `aggregate_entry`. It is also why a newly registered server is
    /// never anonymous by default — reaching anonymous callers is
    /// always a name added here.
    ///
    /// Read only when `server_ids` is absent; ignored entirely when it
    /// is present. It stays required either way — it is the only
    /// spelling a gateway one release behind the control plane can
    /// read.
    #[schemars(length(min = 1))]
    pub servers: Vec<String>,

    /// The same allowlist written by MCP server resource id
    /// (`mcp_servers/<id>`) instead of by server name, so renaming a
    /// server does not drop it out of the anonymous ceiling.
    ///
    /// Present — including as an empty array — it is authoritative and
    /// `servers` is ignored. An empty array therefore admits no server
    /// at all: every `/mcp/{server}` entry closes, and so does the
    /// aggregated `/mcp` entry even with `aggregate_entry` set, since
    /// an open door onto an empty room reads as enabled, serves
    /// nothing, and suppresses the `WWW-Authenticate` discovery hint a
    /// standard client would otherwise follow. An id naming no
    /// registered server admits nothing, and the other entries are
    /// unaffected. Absent or `null`, the allowlist falls back to
    /// `servers`.
    ///
    /// A gateway one release behind the control plane does not read
    /// this field and applies `servers` instead, so the two spellings
    /// must be written to mean the same thing. For a non-empty array
    /// that is simply the current names of the servers it lists. The
    /// empty array has no name-form spelling at all — `servers` is
    /// required and non-empty on every release — so a control plane that
    /// offers it MUST keep an older gateway from reading a permissive
    /// `servers` beside it; emptying the ceiling would otherwise close
    /// it on new gateways and leave it open on older ones, which is the
    /// wrong direction for an access control. Even then the older
    /// gateway keeps serving the aggregated entry when `aggregate_entry`
    /// is set: that entry closing on an empty ceiling is a rule only
    /// this release knows, and no `servers` value can carry it back.
    ///
    /// It cannot express "every server": each entry names one server
    /// exactly and an id is never a glob, so an enumeration of the
    /// servers registered today silently fails to cover one registered
    /// tomorrow. To admit every server, present and future, leave this
    /// absent and use the name form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_ids: Option<Vec<String>>,

    /// Whether the aggregated `/mcp` endpoint ALSO serves anonymous
    /// callers. It exposes the same allowlisted servers, under their
    /// `<server>__<tool>` namespaced names. It cannot stand in for the
    /// allowlist: with no server allowlisted the aggregated entry stays
    /// closed whatever this says, the same way every scoped entry does.
    ///
    /// Off by default: it is the entry a standard MCP client uses for
    /// OAuth discovery, and the namespaced names are not what a client
    /// migrating from a single-server endpoint uses. Turning it on
    /// suppresses the `WWW-Authenticate` discovery hint there, since a
    /// no-credential request succeeds instead of producing the 401 that
    /// carries it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub aggregate_entry: bool,
}

