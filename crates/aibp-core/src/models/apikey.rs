//! `ApiKey` entity — the caller-facing credential presented in
//! `Authorization: Bearer <plaintext>` (spec §3, §7).
//!
//! The control plane (prd-09a §9A.7B.4) stores a KV payload with
//! **`key_hash`** (SHA-256 hex of the plaintext bearer) instead of
//! the plaintext. cp-api stores only the hash and shows the
//! plaintext to the user exactly once at create time. The DP proxy
//! hashes incoming bearer tokens (`aibp-proxy/src/auth.rs`) and
//! looks up by the hash. Net security win: no plaintext API key
//! ever sits in the DB or KV.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::mcp_policy::McpAccess;
use super::rate_limit::{McpRateLimit, RateLimit};
use crate::resource::Resource;

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ApiKey {
    /// SHA-256 hexadecimal hash of the plaintext bearer. The proxy hashes
    /// incoming bearer tokens before lookup.
    #[schemars(length(min = 1))]
    pub key_hash: String,

    /// Operator-facing label for this key, as shown in the dashboard.
    /// Read by the `${request.api_key.name}` header template
    /// (AIBP-Cloud#1112) and as the `api_key_name` metric label; never
    /// used for authentication or routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,

    /// Model names this key may use, matched as single-`*` globs. Read only
    /// when `allowed_model_ids` is absent; ignored entirely when it is
    /// present. When both are omitted the key may use no model — model
    /// access is granted explicitly.
    #[serde(default)]
    pub allowed_models: Vec<String>,

    /// Models this key may use, named by resource id rather than by name, so
    /// renaming a model does not change what this key may reach. Present —
    /// including as an empty array — it is authoritative and `allowed_models`
    /// is ignored; each id is resolved against the current models in the
    /// snapshot and the resolved name is matched with the same single-`*`
    /// glob rule. An id naming a wildcard model therefore grants every name
    /// that model's pattern covers — including a name an exact-match model
    /// of its own serves, which is how the name form behaves too. An id
    /// matching no model grants nothing.
    ///
    /// Set to `null` it means the same as omitted: the key falls back to
    /// `allowed_models`. A producer must therefore write `[]`, never
    /// `null`, for a key that is meant to grant no model — the two are
    /// opposite grants, and an empty list is the one that is authoritative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_model_ids: Option<Vec<String>>,

    /// Request, token, and concurrency limits for this key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_limit: Option<RateLimit>,

    /// Team this API key belongs to. Used for matching team-scope
    /// rate limit policies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub team_id: Option<String>,

    /// Org member who owns this key. Used for matching member-scope
    /// rate limit policies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub user_id: Option<String>,

    /// Readable display name of the owning member. Used only for telemetry
    /// labels alongside `user_id`; never used for authentication or routing.
    /// Read only when no `users` document exists for `user_id`; when one
    /// does, its name is used instead. When neither provides a name,
    /// telemetry reports the user name as `"unknown"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_name: Option<String>,

    /// Cost-attribution tags, as tag key to tag value — for example
    /// `{"department": "rnd", "subsidiary": "emea"}`. Every request this key
    /// authenticates is attributed to one value per tag key, resolved when
    /// the request is made with the nearest setting winning: this key's own
    /// value, else the value in the `tags` of the team `team_id` names, else
    /// the value in the `tags` of the member `user_id` names. Different keys
    /// combine, so a request can carry tags from all three. Tags are never
    /// read from the request itself. Keys match `^[a-z][a-z0-9_]{0,62}$`,
    /// values are 1 to 128 characters, and at most 32 entries are allowed.
    /// Omitted or empty means the key adds no tags of its own.
    #[serde(
        default,
        deserialize_with = "crate::models::tags::null_as_empty",
        skip_serializing_if = "crate::models::Tags::is_empty"
    )]
    #[schemars(schema_with = "crate::models::tags::tags_schema")]
    pub tags: crate::models::Tags,

    /// External identity bound to this key for JWT authentication.
    /// When a request presents a valid JWT issued by the
    /// `oidc_providers` entry named in `jwt_provider`, the value of
    /// that provider's `identity_claim` selects the key whose
    /// `jwt_subject` equals it, and the request proceeds with this
    /// key's permissions, rate limits, and budget. The `(jwt_provider,
    /// jwt_subject)` pair is unique within the environment. When
    /// omitted, the key is never selected by JWT authentication.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub jwt_subject: Option<String>,

    /// Name of the `oidc_providers` entry permitted to assert this
    /// key's `jwt_subject`. A subject is only ever resolved for the
    /// trust provider named here, so a second trusted provider cannot
    /// mint a token impersonating this provider's identity of the same
    /// name. Required whenever `jwt_subject` is set; ignored otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub jwt_provider: Option<String>,

    /// This key's own layer of the MCP tool ACL, as namespaced
    /// `<server>__<tool>` glob patterns, or as `allow_ids` / `deny_ids`
    /// entries naming the server by resource id. It is intersected with the
    /// environment and team MCP access policies: every present layer must
    /// allow a tool and no layer may deny it. When omitted the key adds no
    /// constraint of its own — but with no layer present anywhere the grant
    /// is empty, so MCP access is always granted explicitly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp_access: Option<McpAccess>,

    /// Per-MCP-server limits for this key, keyed by the registered MCP server
    /// name — the `<server>` half of the `<server>__<tool>` names the gateway
    /// exposes. A `tools/call` is metered against the entry for the server it
    /// targets **and** the key's own `rate_limit`, each in its own counter, so
    /// a burst against one server never consumes another's budget. A server
    /// with no entry here is bounded by `rate_limit` alone. Only tool calls
    /// are metered; the `initialize` / `tools/list` handshake is not.
    ///
    /// Read only when `mcp_rate_limits_by_id` is absent; ignored entirely
    /// when it is present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp_rate_limits: Option<BTreeMap<String, McpRateLimit>>,

    /// The same per-server limits, keyed by the MCP server's resource id
    /// (`mcp_servers/<id>`) rather than by its name, so renaming a server
    /// does not detach the limit that was set for it.
    ///
    /// Present — including as an empty object — it is authoritative and
    /// `mcp_rate_limits` is ignored; an empty object therefore leaves every
    /// server bounded by `rate_limit` alone. A key naming no registered
    /// server imposes nothing, and the other entries are unaffected. Set to
    /// `null` it means the same as omitted: the key falls back to
    /// `mcp_rate_limits`.
    ///
    /// Each key names one server exactly; there is no "every server" key,
    /// which is the same as today — a server with no entry is bounded by
    /// `rate_limit` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp_rate_limits_by_id: Option<BTreeMap<String, McpRateLimit>>,

    /// A2A agents this key may reach, named by their registered names. Entries
    /// are matched as single-`*` globs, mirroring `allowed_models`: `"*"` grants
    /// every agent and an entry without a `*` matches one agent exactly. When
    /// omitted, set to `null`, or set to an empty list, the key has no A2A
    /// agent access — access is granted explicitly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_agents: Option<Vec<String>>,

    /// Passthrough routes this key may use, named by their registered names.
    /// Entries are matched as single-`*` globs, mirroring `allowed_models`:
    /// `"*"` grants every route and an entry without a `*` matches one route
    /// exactly. When omitted, set to `null`, or set to an empty list, the key
    /// may use no passthrough route — access is granted explicitly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_routes: Option<Vec<String>>,

    /// RFC 3339 timestamp after which the key stops authenticating.
    /// Requests presenting an expired key are rejected with `401`.
    /// When omitted or set to `null`, the key never expires.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,

    /// Administratively disabled. A disabled key is rejected with `401`
    /// until it is enabled again; the key itself is preserved. Treated
