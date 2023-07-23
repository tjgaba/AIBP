//! `A2aAgent` entity — a registered upstream A2A (Agent-to-Agent) agent.
//!
//! Registers an upstream agent that speaks the A2A protocol (HTTP + JSON-RPC
//! 2.0) so the gateway can front it: callers reach it through the gateway's own
//! `/a2a/<name>` endpoint, its agent card is served (with URLs rewritten
//! to the gateway) at `/a2a/<name>/.well-known/agent.json`, and
//! `message/send` / `message/stream` are routed through the same auth / ACL /
//! guardrail / quota pipeline as LLM and MCP traffic. The upstream credential is
//! held by the gateway and is never exposed to the calling client.
//!
//! This is the `a2a_http` backend: a self-hosted agent reached over HTTP.
//! Managed-platform backends (Bedrock AgentCore, Azure AI Foundry, Vertex Agent
//! Engine) and gateway-composed virtual agents are later additions and are not
//! part of this entity yet.
//!
//! etcd path: `{prefix}/a2a_agents/{uuid}`. Secondary index on `name`.

use serde::{Deserialize, Serialize};

use serde_json::{json, Value};

use crate::resource::Resource;

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct A2aAgent {
    /// Operator-facing label, unique within the gateway. It is the path segment
    /// under which the agent is exposed to callers as `/a2a/<name>`, so it must
    /// be a single non-empty URL path segment. The name is interpolated into the
    /// advertised agent-card URL without percent-encoding, so `/`, `?`, `#`, `%`
    /// and whitespace are rejected: `a?b` would advertise a URL whose path is
    /// just `/a2a/a`, and the lookup is an exact match on the stored name.
    // `display_name` is the field's former name; stored documents and
    // callers that still use it keep deserializing (schema-side acceptance
    // lives in `schema::a2a_agent_root_schema`). Re-serialization always
    // emits `name`.
    #[serde(alias = "display_name")]
    #[schemars(
        regex(pattern = "^[^/?#%\\s\\x00-\\x1f\\x7f\u{0080}-\u{009f}]+$"),
        length(min = 1)
    )]
    pub name: String,

    /// The upstream agent's A2A service endpoint, such as
    /// `https://agents.example.com/a2a`, where AIBP sends JSON-RPC 2.0 requests
    /// over HTTP. AIBP looks for the agent card at the well-known path under
    /// this URL's own path first, then under its origin, so both an agent that
    /// owns its domain and one published under a path prefix are reachable
    /// without extra configuration.
    #[schemars(length(min = 1))]
    pub url: String,

    /// The A2A wire-format version this agent speaks. AIBP announces it to the
    /// agent in the `A2A-Version` header on every request, so it must match what
    /// the agent actually serves: an agent reads an absent or mismatched version
    /// as a protocol error and rejects the call.
    #[serde(default)]
    pub protocol_version: A2aProtocolVersion,

    /// How the gateway authenticates to the upstream agent. The credential is
    /// held by the gateway and is not exposed to the calling client. The one
    /// case where the agent sees a caller-supplied credential instead is when
    /// `forward_client_headers` names the slot this `auth_type` fills, which
    /// substitutes the caller's own value for the gateway's rather than
    /// sending both.
    #[serde(default)]
    pub auth_type: A2aAuthType,

    /// Credential AIBP uses to authenticate to the upstream agent. For
    /// `bearer`, AIBP sends it as `Authorization: Bearer <secret>`; for
    /// `api_key`, AIBP sends it as `x-api-key: <secret>`. Leave unset for
    /// `none`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret: Option<String>,

    // Cross-field coupling (`bearer`/`api_key` require a non-empty `secret`) is
    // expressed as an injected `allOf` of `if`/`then` subschemas rather than in
    // this flat struct — see `a2a_agent_credential_coupling`. That keeps the
    // resource flat (no oneOf restructuring) while giving the published schema
    // and every runtime validator one shared definition, so a declarative
    // `resources.yaml` and the control plane reject the same documents.
    /// Maximum time, in milliseconds, to wait for a single upstream operation,
    /// including fetching the agent card or invoking the agent. When omitted,
    /// AIBP applies a built-in default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub timeout_ms: Option<u64>,

    /// Inbound client headers forwarded to this agent, as single-`*` glob
    /// patterns matched case-insensitively against the header name
    /// (`"x-trace-*"`, `"authorization"`). Empty — the default — forwards
    /// nothing. Applies to the agent-card fetch at
    /// `/a2a/<name>/.well-known/agent-card.json` as well as to every JSON-RPC
    /// method served at `/a2a/<name>`, so an agent receives them on
    /// `message/send`, `message/stream` and every task operation alike.
    ///
    /// A header the caller sends more than once is forwarded with its first
    /// value only; the upstream receives one well-formed header rather than a
    /// list this gateway never interpreted. An HTTP/2 caller may split
    /// `cookie` across several header fields, and only the first of them is
    /// forwarded.
    ///
    /// A header named here reaches the agent whatever the gateway would
    /// otherwise do with it. Naming the credential slot `auth_type` would
    /// fill — `authorization` for `bearer`, `x-api-key` for `api_key` — hands
    /// the agent the caller's own credential in place of the gateway's, never
    /// both. That is what lets an internal agent that already authorizes on
    /// the end user's `Authorization` keep doing so unchanged. An agent that
    /// validates the `aud` claim will reject a token minted for the gateway.
    ///
    /// A credential slot, and `traceparent` / `tracestate`, are forwarded only
