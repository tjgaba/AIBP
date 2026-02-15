//! `McpServer` entity — a registered MCP tool source.
//!
//! Registers either an upstream Model Context Protocol (MCP) server the
//! gateway fronts (`type: mcp`), or a REST API described by an OpenAPI
//! document whose operations the gateway itself exposes as tools
//! (`type: openapi`). Either way the tools are aggregated into the gateway's
//! own MCP endpoint under the namespace `<name>__<tool>`, and tool calls are
//! routed back to the source. A gateway-held upstream credential is never
//! exposed to the calling client.
//!
//! etcd path: `{prefix}/mcp_servers/{uuid}`. Secondary index on `name`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::resource::Resource;

/// The WRITE-path pattern for [`McpServer::name`]: the read pattern
/// (`^(?:[^_]|_[^_])*$`, on the field itself) with `*` additionally
/// excluded from both alternatives.
///
/// A name is pasted into the `<server>__<tool>` glob patterns that every
/// name-form MCP grant, deny and anonymous ceiling is written as, and a
/// `*` in it breaks those patterns in BOTH directions — which is why the
/// name, rather than any one call site, is what gets fixed:
///
/// - **wider than written**, wherever the tool half is a literal. A deny
///   of `gh*__read` on a server called `gh*` also matches `ghost__read`:
///   `crate::wildcard` anchors the one `*` between the prefix `gh` and
///   the suffix `__read`, and `ghost__read` satisfies both.
/// - **empty**, wherever the tool half is itself `*` — the shape the
///   anonymous ceiling always builds. `gh*__*` carries TWO `*`, and
///   `wildcard_matches` refuses any pattern with more than one, so such a
///   ceiling admits nothing at all, not even that server's own tools.
///
/// New names may not carry one; stored rows that already do keep loading,
/// because the lenient read schema is left on the looser pattern
/// (`aibp-etcd`'s loader skips a row it cannot validate, and skipping the
/// row is a strictly worse outcome than a name that globs).
pub const NAME_PATTERN_STRICT: &str = r"^(?:[^_*]|_[^_*])*$";

// `Eq` is deliberately absent: `spec` holds a `serde_json::Value`, which is
// only `PartialEq` (JSON numbers are floats).
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct McpServer {
    /// Operator-facing label, unique within the gateway. It is used as the
    /// namespace prefix for this server's tools, which are exposed to clients as
    /// `<name>__<tool>`, so it must not contain the reserved separator `__`.
    // `display_name` is the field's former name; stored documents and
    // callers that still use it keep deserializing (schema-side acceptance
    // lives in `schema::mcp_server_root_schema`). Re-serialization always
    // emits `name`.
    #[serde(alias = "display_name")]
    // The name is the tool-namespace prefix: this server's tools are exposed to
    // MCP clients as `<name>__<tool>` and parsed back with `split_once("__")`
    // (see `aibp_mcp::gateway`). So the name must contain no `__` AND must not
    // end in `_`: `gh_` + `x` and `gh` + `_x` both serialize to `gh___x`, and the
    // split resolves the former to the non-existent server `gh`. The pattern
    // below rejects both shapes on every configuration path; the WRITE path
    // additionally rejects a `*` (`NAME_PATTERN_STRICT`, whose doc has the two
    // ways such a name breaks the patterns built from it), which stays out of
    // the read pattern so a row that already carries one keeps loading.
    #[schemars(regex(pattern = "^(?:[^_]|_[^_])*$"), length(min = 1))]
    pub name: String,

    /// What backs this server: a real upstream MCP server (`mcp`, the
    /// default), or a plain REST API described by an OpenAPI document
    /// (`openapi`) whose operations the gateway itself exposes as MCP tools.
    #[serde(rename = "type", default)]
    pub server_type: McpServerType,

    /// For `type: mcp`, the upstream server's MCP endpoint URL, reached over
    /// the Streamable HTTP transport, such as `https://api.example.com/mcp`.
    /// For `type: openapi`, the REST API's base URL that generated tool calls
    /// are issued against, such as `https://erp.internal/api/v1`.
    #[schemars(length(min = 1))]
    pub url: String,

    /// The OpenAPI 3.x document (as a JSON object) whose operations become
    /// this server's tools. Required when `type` is `openapi`; ignored
    /// otherwise. A document with no operation that can become a tool is
    /// rejected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<serde_json::Value>,

    /// Header name the API key is sent under when `type` is `openapi` and
    /// `auth_type` is `api_key`. Defaults to `x-api-key` when unset. Ignored
    /// for `type: mcp`, whose API-key header is fixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub api_key_header: Option<String>,

    /// Transport used to reach the upstream server. Streamable HTTP is the only
    /// supported transport.
    #[serde(default)]
    pub transport: McpTransport,

    /// How the gateway authenticates to the upstream server. A gateway-held
    /// credential (`bearer`, `api_key`, `oauth2`, `oauth2_token_exchange`) is
    /// never exposed to the calling client. `oauth_delegate` holds none: the
    /// caller's own upstream token is relayed instead.
    #[serde(default)]
    pub auth_type: McpAuthType,

    /// Authentication credential for the upstream server. Its meaning follows
    /// `auth_type`: the bearer token when `auth_type` is `bearer` (sent as
    /// `Authorization: Bearer <secret>`), the API key when `auth_type` is
    /// `api_key` (sent as `x-api-key: <secret>`, or under `api_key_header`
    /// for `type: openapi`), or the OAuth client secret when `auth_type` is
    /// `oauth2` or `oauth2_token_exchange`. Leave unset when `auth_type` is
    /// `none` or `oauth_delegate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret: Option<String>,

    // Cross-field coupling (`auth_type` → credential set, and the openapi-only
    // `spec`/`api_key_header` fields) is expressed as an injected `allOf` of
    // `if`/`then` subschemas rather than in this flat struct — see
    // `mcp_server_credential_coupling`. That keeps the resource flat (no oneOf
    // restructuring) while giving the published schema and every runtime
    // validator one shared definition.
    /// OAuth client identifier the gateway authenticates to `token_url` with.
    /// Required when `auth_type` is `oauth2` or `oauth2_token_exchange`;
    /// ignored otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id: Option<String>,

    /// OAuth token endpoint URL where the gateway obtains the upstream access
    /// token, such as `https://auth.example.com/oauth/token`. Required when
    /// `auth_type` is `oauth2` or `oauth2_token_exchange`; ignored otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_url: Option<String>,

    /// OAuth scopes to request. Joined with spaces into the `scope` parameter
    /// of the token request. Used when `auth_type` is `oauth2` (optional) or
    /// `oauth2_token_exchange` (required, at least one — for `entra_obo` the
    /// target API's scope, such as `api://<app-id>/.default`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scopes: Option<Vec<String>>,

    /// Token exchange protocol used when `auth_type` is
    /// `oauth2_token_exchange`. Required for that `auth_type`; ignored
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_exchange_profile: Option<McpTokenExchangeProfile>,

    /// MCP protocol revision the gateway uses when connecting to this
    /// upstream server. When omitted, the gateway opens the session with the
    /// `initialize` handshake, which negotiates among the pre-2026 protocol
    /// revisions — the right choice for most servers, including `2026-07-28`
    /// servers that keep backward compatibility. Set `2026-07-28` for a
    /// server that requires the stateless MCP `2026-07-28` revision
    /// (handshake-free `server/discover` startup); the connection fails
    /// rather than silently downgrading when the server does not support the
    /// configured revision. Only used when `type` is `mcp`; ignored for
    /// `type: openapi`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<McpProtocolVersion>,

    /// Inbound client headers forwarded to this server, as single-`*`
    /// glob patterns matched case-insensitively against the header name
    /// (`"x-trace-*"`, `"authorization"`). Empty — the default — forwards
    /// nothing. Applies to both `type: mcp` and `type: openapi`, so a REST
    /// API exposed here as tools receives them on every tool call.
    ///
    /// A header the caller sends more than once is forwarded with its
    /// first value only; the upstream receives one well-formed header
    /// rather than a list this gateway never interpreted. An HTTP/2
    /// caller may split `cookie` across several header fields, and only
    /// the first of them is forwarded.
    ///
    /// A header named here reaches the server whatever the gateway would
    /// otherwise do with it. Naming the credential slot `auth_type` would
    /// fill — `authorization` for `bearer` and `oauth2`, `api_key_header`
    /// for `api_key` — hands the server the caller's own credential in
    /// place of the gateway's, never both. `oauth_delegate` and
    /// `oauth2_token_exchange` own `authorization` themselves, so naming it
    /// on such a server has no effect. That is what lets an internal
    /// server that already authorizes on the end user's `Authorization`
    /// keep doing so unchanged. A server that validates the `aud` claim
    /// will reject a token minted for the gateway.
    ///
    /// A credential slot, and `traceparent` / `tracestate`, are forwarded
    /// only when a pattern names them exactly — a glob such as `"*"` or
    /// `"x-*"` is a statement about the operator's own headers, not
    /// consent to hand a third party the caller's credential or to graft
    /// the caller's trace onto that party's telemetry.
    ///
    /// Headers whose forwarding would break the exchange rather than
    /// change who it comes from are never forwarded whatever the patterns
    /// say: `host`, the hop-by-hop headers that describe the caller's own
