//! The downstream-facing MCP gateway endpoint.
//!
//! [`McpGateway`] makes AIBP look like a single MCP server to a downstream
//! agent while fronting N registered upstream servers (each an [`McpBridge`]).
//! It is the other half of the dual role: an MCP *client* to each upstream
//! (via [`crate::RmcpBridge`]) and an MCP *server* to the agent (this type,
//! served over Streamable HTTP by [`streamable_http_service`]).
//!
//! Two operations, mirroring the upstream surface:
//! - `tools/list` fans out across every upstream and returns one aggregated
//!   list, each tool namespaced `server<SEP>tool`. An upstream that fails to
//!   list is skipped (its tools are simply absent), so one bad upstream does
//!   not blind the agent to the rest.
//! - `tools/call` strips the namespace prefix and routes to the owning
//!   upstream.
//!
//! A gateway may instead be **scoped** to a single upstream
//! ([`McpGateway::from_snapshot_scoped`], mounted at `/mcp/{server}`): it then
//! serves that server's tools under their original, un-namespaced names while
//! ACL decisions keep evaluating the namespaced form.
//!
//! The aggregator holds no per-session state, so governance never depends on
//! a transport session — which keeps it aligned with the stateless direction
//! of the MCP 2026-07-28 revision. Its only per-request state is the
//! [`ToolsListCounts`] slot a `tools/list` fills in for the mount's access
//! log, and a gateway is built per request.
//!
//! Wiring this endpoint behind the gateway's auth / per-tool ACL / quota /
//! observability pipeline (and sourcing upstreams from the resource snapshot)
//! is the next step; this type takes an explicit set of upstreams and is not
//! yet mounted on any production listener.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorData,
    ListToolsResult, PaginatedRequestParams, ProtocolVersion, ServerCapabilities, ServerInfo, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{RoleServer, ServerHandler};

use aibp_core::models::{
    ApiKey, LiveMcpServerIndex, McpPolicy, McpPolicyScope, McpServerAllowlist, McpServerIndex,
    McpServerType, McpToolRef,
};
use aibp_core::{AibpSnapshot, ResourceEntry};

use crate::bridge::{
    forwarded_client_headers, upstream_from_mcp_server, CallerCredentials, EphemeralBridge,
    McpBridge,
};
use crate::error::{McpError, TokenExchangeError, TokenExchangeFailure};
use crate::openapi::OpenApiBridge;

/// Separator between an upstream server's registered name and a tool name in
/// the aggregated namespace, e.g. `github__create_issue`. Server names must
/// not contain it; tool names may (we split on the first occurrence).
pub const TOOL_NAMESPACE_SEPARATOR: &str = "__";

/// Every protocol version `/mcp` serves, oldest first: the Streamable HTTP
/// generations (`2025-03-26` onward) plus the stateless `2026-07-28`
/// revision. The single source of truth for `initialize` negotiation,
/// `server/discover`, and the proxy layer's `MCP-Protocol-Version` header
/// gate — one list so the three can never drift.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[ProtocolVersion] = &[
    ProtocolVersion::V_2025_03_26,
    ProtocolVersion::V_2025_06_18,
    ProtocolVersion::V_2025_11_25,
    ProtocolVersion::V_2026_07_28,
];

/// [`SUPPORTED_PROTOCOL_VERSIONS`] as plain strings, for callers that gate on
/// the `MCP-Protocol-Version` HTTP header without depending on rmcp types
/// (the proxy layer). Kept in lockstep by `supported_version_lists_agree`.
pub const SUPPORTED_PROTOCOL_VERSION_NAMES: &[&str] =
    &["2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"];

/// One registered upstream: its gateway-facing name and the live bridge to it.
struct NamedUpstream {
    name: String,
    bridge: Arc<dyn McpBridge>,
}

/// Strip `server`'s namespace prefix from `name`: `Some(bare)` when `name`
/// is `<server>__<bare>`, `None` otherwise. The one primitive both the
/// scoped gateway and the proxy's attribution peek use to interpret a tool
/// name on `/mcp/{server}`, so the two can never drift. Prefix matching is
/// by whole-string prefix (not first-separator split), so a server name
/// that itself ends in `_` still namespaces cleanly.
pub fn strip_server_prefix<'a>(server: &str, name: &'a str) -> Option<&'a str> {
    name.strip_prefix(server)
        .and_then(|rest| rest.strip_prefix(TOOL_NAMESPACE_SEPARATOR))
}

/// Which tools a gateway instance may expose and call, in the namespaced
/// `<server>__<tool>` form. Built per request from the caller's API key and
/// the environment's / the key's team's MCP access policies, so MCP tool
/// access is governed by the same key object as LLM access.
///
/// Three layers of identical shape contribute: the environment policy, the
/// key's team policy, and the key's own `mcp_access` block. A tool is
/// permitted only when **every present** allow layer admits it and **no**
/// deny pattern matches it — allow intersects, deny unions, and no layer can
/// widen what another one already narrowed. A layer that is absent or
/// disabled contributes nothing; with no allow layer at all the ACL grants
/// nothing, so MCP access is always granted explicitly.
///
/// Each side of each layer is written EITHER as `<server>__<tool>` name
/// patterns or as `{server_id, tool}` entries naming the server by resource
/// id ([`McpToolRef`]); the id spelling wins for the side that carries it.
/// The two decide the same question, so the ACL keeps a resolved
/// name → id index of the registered servers and evaluates whichever
/// spelling a layer used against the one tool name the caller addressed.
#[derive(Clone)]
pub struct ToolAcl {
    /// Conjunctive allow layers: a tool must match every layer.
    allow: Vec<AllowLayer>,
    /// Deny rules; any match rejects the tool, overriding every allow
    /// layer.
    deny: Vec<DenyRule>,
    /// The registered servers this ACL resolves ids against, as of the
    /// snapshot it was built from. Only [`ToolAcl::resolve`] populates it;
    /// [`ToolAcl::allow_all`] and [`ToolAcl::from_allowed`] leave it empty.
    ///
    /// An id-form layer on an ACL without it resolves nothing and so
    /// admits nothing — fail-closed, but indistinguishable from a grant
    /// that is simply empty. That used to be unreachable, because only
    /// `resolve` could produce an id-form layer;
    /// [`ToolAcl::narrowed_to_allowlist`] can now append one to any ACL,
    /// so the pairing is asserted there instead.
    servers: Arc<McpServerIndex>,
    /// Whether any layer here came from actual configuration, as opposed to
    /// the deny-by-default empty layer [`ToolAcl::resolve`] falls back to.
    /// Read only by [`ToolAcl::has_grant`], to tell the two reasons an empty
    /// `tools/list` can have apart.
    granted: bool,
}

#[derive(Clone)]
enum AllowLayer {
    /// The layer admits every tool.
    All,
    /// The layer admits tools matching any of these single-`*` glob patterns.
    Patterns(Vec<String>),
    /// The layer admits tools named by server id plus a tool-name glob. An
    /// empty list admits nothing, exactly as an empty pattern list does.
    Refs(Vec<McpToolRef>),
}

/// One deny entry, in whichever spelling its layer used.
#[derive(Clone)]
enum DenyRule {
    Pattern(String),
    Ref(McpToolRef),
}

/// Whether `entry` names the tool the caller addressed, which
/// [`McpServerIndex::address`] has resolved to `(server id, bare tool)`.
///
/// The server half is compared as an exact id, never glob-matched: a
/// registered name may legally contain a `*`, so pasting the resolved name
/// into a pattern would let one server's grant reach another's tools.
fn ref_matches(entry: &McpToolRef, addressed: Option<(&str, &str)>) -> bool {
    let Some((server_id, tool)) = addressed else {
        return false;
    };
    entry.server_id == server_id && aibp_core::wildcard::wildcard_matches(&entry.tool, tool)
}

impl AllowLayer {
    /// A bare `"*"` entry is folded into [`AllowLayer::All`]; every other
    /// list stays a pattern set (including the empty list, which admits
    /// nothing).
    fn from_patterns(patterns: &[String]) -> Self {
        if patterns.iter().any(|p| p == "*") {
            Self::All
        } else {
            Self::Patterns(patterns.to_vec())
        }
    }

    /// The layer for one `allow` / `allow_ids` pair: the id spelling decides
    /// whenever it is present, an empty array included.
    fn from_sides(patterns: &[String], ids: Option<&Vec<McpToolRef>>) -> Self {
        match ids {
            Some(refs) => Self::Refs(refs.clone()),
            None => Self::from_patterns(patterns),
        }
    }

    fn admits(&self, namespaced_tool: &str, addressed: Option<(&str, &str)>) -> bool {
        match self {
            Self::All => true,
            Self::Patterns(patterns) => patterns
                .iter()
                .any(|p| aibp_core::wildcard::wildcard_matches(p, namespaced_tool)),
            Self::Refs(refs) => refs.iter().any(|r| ref_matches(r, addressed)),
        }
    }
}

impl DenyRule {
    /// The deny rules for one `deny` / `deny_ids` pair, in the spelling the
    /// layer used.
    fn from_sides(patterns: &[String], ids: Option<&Vec<McpToolRef>>) -> Vec<Self> {
        match ids {
            Some(refs) => refs.iter().cloned().map(Self::Ref).collect(),
            None => patterns.iter().cloned().map(Self::Pattern).collect(),
        }
    }

    fn matches(&self, namespaced_tool: &str, addressed: Option<(&str, &str)>) -> bool {
        match self {
            Self::Pattern(p) => aibp_core::wildcard::wildcard_matches(p, namespaced_tool),
            Self::Ref(r) => ref_matches(r, addressed),
        }
    }
}

impl ToolAcl {
    /// The unrestricted ACL — every aggregated tool is exposed. Gateways
    /// start here until scoped with [`McpGateway::with_tool_acl`].
    fn allow_all() -> Self {
        Self {
            allow: vec![AllowLayer::All],
            deny: Vec::new(),
            servers: Arc::new(McpServerIndex::default()),
            granted: true,
        }
    }

    /// Narrow this ACL to the tools of the allowlisted servers, as an
    /// additional conjunctive allow layer: the result permits a tool only
    /// if the ACL already did AND the tool belongs to one of them.
    ///
    /// Used for anonymous callers (AIBP-Cloud#1313), whose configured
    /// server allowlist is a ceiling on the bound principal rather than
    /// just an entry gate. Expressing it as a layer — instead of
    /// filtering `tools/list` at the endpoint — is what makes the
    /// aggregated and scoped endpoints agree: `permits` is the single
    /// point both listing and calling go through, and it evaluates the
    /// namespaced form on either endpoint.
    ///
    /// Either spelling of the allowlist becomes the layer it already has:
    /// names become `<server>__*` patterns, ids become `{server_id, tool:
    /// "*"}` entries resolved against this ACL's server index. An empty
    /// allowlist admits nothing under both, which is exactly right: an
    /// anonymous principal with no listed server has no tools.
    pub fn narrowed_to_allowlist(mut self, allowlist: &McpServerAllowlist) -> Self {
        self.allow.push(match allowlist {
            // Built directly rather than via `from_patterns`: every entry
            // here is `<server>__*`, never a bare `*`, so the
            // all-admitting fold that helper performs must not apply.
            McpServerAllowlist::Names(names) => AllowLayer::Patterns(
                names
                    .iter()
                    .map(|s| format!("{s}{TOOL_NAMESPACE_SEPARATOR}*"))
                    .collect(),
            ),
            McpServerAllowlist::Ids(ids) => {
                debug_assert!(
                    ids.is_empty() || !self.servers.is_empty(),
                    "an id-spelled ceiling resolves through the index only \
                     `ToolAcl::resolve` builds; laid over an ACL without one it \
                     admits nothing at all"
                );
                AllowLayer::Refs(
                    ids.iter()
                        .map(|id| McpToolRef {
                            server_id: id.clone(),
                            tool: "*".to_string(),
                        })
                        .collect(),
                )
            }
        });
        self
    }

    /// Build a single-layer ACL from one allow list: an empty list grants no
    /// tools, a list containing `"*"` grants all, otherwise the listed
    /// patterns are matched as single-`*` globs (see [`ToolAcl::permits`]).
    /// No deny side — any caller serving external traffic resolves the full
    /// layered ACL with [`ToolAcl::resolve`] instead.
    pub fn from_allowed(allowed: Option<&[String]>) -> Self {
        Self {
            allow: vec![AllowLayer::from_patterns(allowed.unwrap_or(&[]))],
            deny: Vec::new(),
            servers: Arc::new(McpServerIndex::default()),
            granted: true,
        }
    }

    /// Resolve the effective ACL for `key` from the `mcp_policies` in
    /// `snapshot`.
    ///
    /// Up to three layers apply, each an `allow`/`deny` pair: the
    /// environment policy, the key's team policy, and the key's own
    /// `mcp_access` block. Allow sides intersect (a layer can only narrow
    /// what the others left), deny sides union and always win. A layer that
    /// is absent — no row, a disabled row, or no `mcp_access` block —
    /// contributes neither side.
    ///
    /// Each layer writes each of its two sides either as `<server>__<tool>`
    /// name patterns or as `{server_id, tool}` entries; a side that carries
    /// the id spelling is decided by it alone, an empty array included. The
    /// two spellings mix freely across layers and across the two sides of
    /// one layer, because every layer is resolved against the same
    /// addressed tool.
    ///
    /// With no allow layer at all the ACL grants nothing: MCP access is
    /// granted explicitly, never by the absence of configuration.
    pub fn resolve(snapshot: &AibpSnapshot, servers: &LiveMcpServerIndex, key: &ApiKey) -> Self {
        // Grant side: pick the governing row per scope deterministically
        // (lowest id wins) so a duplicated row — the writer enforces
        // uniqueness — can only ever produce a stable outcome. Deny side:
        // union across EVERY enabled row that applies to this key, so a
        // deny pattern can never disappear by losing a duplicate-row
        // tie-break.
        let mut env_policy: Option<Arc<ResourceEntry<McpPolicy>>> = None;
        let mut team_policy: Option<Arc<ResourceEntry<McpPolicy>>> = None;
        let mut deny: Vec<DenyRule> = Vec::new();
        for entry in snapshot.mcp_policies.entries() {
            if !entry.value.enabled {
