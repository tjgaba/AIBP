//! `McpPolicy` entity — environment-level and team-level MCP tool access
//! policies stored in etcd under `mcp_policies/<uuid>`.
//!
//! MCP tool access is resolved from up to three layers of the same shape,
//! each an `allow`/`deny` pattern pair: the `env`-scoped policy, the
//! `team`-scoped policy of the key's team, and the key's own `mcp_access`
//! block. A tool is permitted when **every present layer** allows it and
//! **no** layer denies it — allow intersects, deny unions. A layer that is
//! absent (no policy row, a disabled one, or no `mcp_access` block) imposes
//! no constraint; with no layer present at all the grant is empty, so MCP
//! access is always granted explicitly.
//!
//! Because `allow` is required on every layer, a layer that only wants to
//! subtract tools spells its allow side `["*"]`. The effective-ACL
//! computation lives with the MCP gateway endpoint, which resolves it per
//! request.

use serde::{Deserialize, Serialize};

use super::mcp_ref::McpToolRef;
use crate::resource::Resource;

/// Which API keys an MCP access policy applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum McpPolicyScope {
    /// Applied to every key in the environment.
    Env,
    /// Applied to the keys belonging to the team named by `scope_ref`, on
    /// top of the environment policy rather than in place of it.
    Team,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpPolicy {
    /// Which API keys the policy applies to: the whole environment or one
    /// team.
    pub scope: McpPolicyScope,

    /// Team identifier the policy targets. Required when `scope` is `team`;
    /// omitted for an environment policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub scope_ref: Option<String>,

    /// Namespaced `<server>__<tool>` patterns this layer allows. Entries are
    /// matched as single-`*` globs: `"*"` allows every tool, `"<server>__*"`
    /// every tool on one server, and an entry without a `*` matches one tool
    /// exactly. An empty list allows nothing, which is how a policy blocks
    /// all MCP access; a policy that only means to subtract tools writes
    /// `["*"]` here and lists them under `deny`.
    ///
    /// The write path requires the field (the strict schema adds it to
    /// `required`), so a layer never allows something by omission. The
    /// runtime loader defaults it to empty instead of rejecting the row:
    /// a document written before the layered shape would otherwise fail
    /// to deserialize, and a skipped `api_key` row stops authenticating
    /// altogether rather than merely losing MCP access.
    ///
    /// Read only when `allow_ids` is absent; ignored entirely when it is
    /// present.
    #[serde(default)]
    pub allow: Vec<String>,

    /// This layer's allow side written by MCP server resource id instead of
    /// by server name, so renaming a server does not change what the layer
    /// allows. Each entry names one MCP server by the id it is registered
    /// under and one tool by name, the tool matched as a single-`*` glob
    /// against the bare tool name.
    ///
    /// Present — including as an empty array — it is authoritative and
    /// `allow` is ignored; an empty array therefore allows nothing. Set to
    /// `null` it means the same as omitted: the layer falls back to `allow`.
    ///
    /// It cannot express "every server": each entry names one server
    /// exactly and `server_id` is never a glob, so an enumeration of the
    /// servers registered today silently fails to cover one registered
    /// tomorrow. To allow (or deny) every server, present and future,
    /// leave this absent and use the name form's `"*"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_ids: Option<Vec<McpToolRef>>,

    /// Namespaced `<server>__<tool>` patterns subtracted from the effective
