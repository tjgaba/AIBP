//! Referring to an MCP server by its resource id instead of by its name.
//!
//! Every MCP grant a key or a policy carries used to name its server
//! literally, as the `<server>` half of the namespaced `<server>__<tool>`
//! form the gateway exposes: an `mcp_access` / `mcp_policies` allow or deny
//! pattern, and a per-key MCP rate-limit entry. Renaming a registered server
//! therefore invalidated every document that named it, and the control plane
//! had to rewrite each of them.
//!
//! Each of those sites now also accepts the server's resource id, with the
//! tool still named. The id survives a rename, so the referencing document
//! never has to be rewritten — and because the client-facing namespace is
//! still the server's CURRENT name, a rename changes what callers type and
//! nothing else.

use std::collections::HashMap;
use std::sync::Arc;

use arc_swap::ArcSwapOption;
use serde::{Deserialize, Serialize};

use super::mcp_server::McpServer;
use super::AibpSnapshot;
use crate::snapshot::ResourceTable;

/// One tool on one MCP server, the server named by its resource id and the
/// tool by name.
///
/// The tool half is matched with the same single-`*` glob rule the name form
/// uses, so `tool: "*"` is the id spelling of `<server>__*`. The server half
/// is an exact id: it is compared against the id of the server the addressed
/// tool actually belongs to, never glob-matched, so a server whose *name*
/// happens to contain a `*` cannot widen a grant.
///
/// Both halves are required on the WRITE path and defaulted by the runtime
/// loader — the strict schemas add them to this definition's `required`,
/// the types do not. An entry these were required of at the type level
/// would fail to deserialize, and the loader skips a row it cannot
/// deserialize whole: one malformed entry in one `allow_ids` array would
/// stop the entire `api_key` from authenticating any traffic at all, not
/// merely lose it MCP access. Defaulted, the malformed entry matches
/// nothing instead — an empty `server_id` names no registered server, and
/// an empty `tool` glob covers no tool name the gateway exposes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct McpToolRef {
    /// Resource id of the registered MCP server (`mcp_servers/<id>`) this
    /// entry refers to. An id matching no registered server refers to
    /// nothing: the entry never matches, and the other entries are
    /// unaffected.
    #[serde(default)]
    pub server_id: String,

    /// Tool on that server, matched as a single-`*` glob against the bare
    /// tool name — the part after the `<server>__` namespace prefix. `"*"`
    /// covers every tool the server exposes.
    #[serde(default)]
    pub tool: String,
}

/// The registered MCP servers' names, mapped to the resource ids they are
/// stored under — the direction an ACL check needs, because the tool name a
/// client sends carries the server's NAME.
