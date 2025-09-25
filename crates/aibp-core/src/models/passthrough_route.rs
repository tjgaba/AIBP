//! `PassthroughRoute` entity — an explicit passthrough binding from a
//! gateway entry (path prefix and/or inbound `Host`) to one upstream target.
//!
//! Replaces the removed implicit `/passthrough/:provider/*rest` tunnel: the
//! route names its own upstream and credential handling instead of borrowing
//! them from "the first accessible Model of the provider", so there is no
//! implicit-selection ambiguity (AIBP-Cloud#1127) and no forced credential
//! replacement (AIBP-Cloud#1312).
//!
//! etcd path: `{prefix}/passthrough_routes/{uuid}`. Secondary index on `name`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::resource::Resource;

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct PassthroughRoute {
    /// Operator-facing label, unique within the gateway. Referenced by API
    /// keys' `allowed_routes` globs and used for usage attribution.
    #[serde(alias = "display_name")]
    #[schemars(length(min = 1))]
    pub name: String,

    /// Gateway path prefix this route serves, e.g. `/passthrough/openai`.
    /// Must start with `/`.
    ///
    /// How the prefix is treated depends on the target shape: a
    /// `target_url` route MOUNTS at the prefix, so it is stripped before
    /// the remainder is joined to the target base; a `preserve_host` route
    /// MIRRORS an upstream that owns its own path space, so the prefix only
    /// selects which requests the route claims and the complete path is
    /// forwarded unchanged.
    ///
    /// A route WITHOUT `hosts` must not claim a
    /// reserved gateway namespace (`/v1`, `/mcp`, `/a2a`, health probes) —
    /// the typed routes would shadow it. A route WITH `hosts` may use any
    /// prefix: host-matched requests dispatch ahead of the typed routes,
    /// which is what lets a forward proxy relay an upstream's own
    /// namespace (e.g. Copilot's `/mcp/...` on its chat host).
    /// At least one of `path_prefix` / `hosts` is required; when both are
    /// set the request must satisfy both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(regex(pattern = "^/"), length(min = 1))]
    pub path_prefix: Option<String>,

    /// Inbound `Host` values this route serves (the forward-proxy entry:
    /// a TLS-terminating device delivers plaintext traffic with the
    /// original host, e.g. `api.githubcopilot.com`). Matched
    /// case-insensitively, ignoring any `:port` suffix; a leading `*.`
    /// wildcard matches exactly one extra label
    /// (`*.githubcopilot.com` matches `proxy.githubcopilot.com`).
    /// Host-matched requests keep their full path (no prefix stripping
    /// unless `path_prefix` also matched).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hosts: Option<Vec<String>>,

    /// Explicit upstream base URL, e.g. `https://api.openai.com`. The
    /// matched request's remainder path and query are appended. Exactly one
    /// of `target_url` / `preserve_host` must be configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub target_url: Option<String>,

    /// Derive the target from the request's own `Host` header
    /// (`https://<host>`), for forward-proxy routes that fan one route out
    /// over several official hosts. Only legal when `hosts` is set — the
    /// matched allowlist is what makes the derived target non-attacker-
    /// controlled (SSRF guard).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preserve_host: bool,

    /// How the gateway authenticates the caller on this route.
    #[serde(default)]
    pub auth_mode: PassthroughAuthMode,

    /// Header carrying the gateway credential (API key or JWT) when
    /// `auth_mode` is `header_key`, e.g. `x-aibp-api-key`. Lets
    /// `Authorization` carry the caller's own upstream credential. The
    /// header is stripped before forwarding. Lowercase-only so the
    /// forbidden credential-slot list in the coupling is exhaustive
    /// (matching is case-insensitive on the wire regardless). Required
    /// for `header_key`; ignored otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(regex(pattern = "^[!#$%&'*+.^_`|~0-9a-z-]+$"), length(min = 1))]
    pub auth_header_name: Option<String>,

    /// The API key this route's traffic runs as when `auth_mode` is
    /// `anonymous`: its `allowed_routes`, rate limits, budget and usage
    /// attribution all apply, so anonymous traffic keeps a stable,
    /// governable principal. Required for `anonymous`; ignored otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub anonymous_key_id: Option<String>,

    /// Client source CIDRs allowed to use this route. Required (non-empty)
    /// when `auth_mode` is `anonymous` — network reachability is the only
    /// gate left in front of the anonymous principal. Optional hardening
    /// for the other modes; unset means no route-level restriction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_cidrs: Option<Vec<String>>,

    /// How the upstream credential is produced.
    #[serde(default)]
    pub credential_mode: PassthroughCredentialMode,

    /// ProviderKey whose secret is injected upstream when `credential_mode`
    /// is `inject` (per-provider auth shape: `x-api-key` +
    /// `anthropic-version` for Anthropic, `Authorization: Bearer` otherwise;
    /// its `strip_headers` and TLS settings apply). Required for `inject`;
    /// forbidden for `forward_client`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub provider_key_id: Option<String>,

    /// Optional header carrying the end-user identity injected by the
    /// upstream network device (e.g. `x-aibp-user`). Its value is recorded
    /// on the usage event for per-employee audit attribution and stripped
    /// before forwarding. Lowercase-only so the forbidden credential-slot
    /// list in the coupling is exhaustive; credential-bearing names
    /// (`authorization`, `cookie`, …) are rejected outright — their value
    /// on the usage event would be credential retention, not identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(regex(pattern = "^[!#$%&'*+.^_`|~0-9a-z-]+$"), length(min = 1))]
    pub identity_header: Option<String>,

    /// Inbound client headers forwarded to the upstream even when this
    /// route would otherwise strip them, as single-`*` glob patterns
    /// matched case-insensitively against the header name
    /// (`"authorization"`, `"x-trace-*"`). Empty — the default — overrides
    /// no stripping.
    ///
    /// A header the caller sends more than once is forwarded with every
    /// value preserved.
    ///
    /// A route forwards the caller's headers by default, so this field
    /// only matters for the ones it removes: the ProviderKey's
    /// `strip_headers` under `credential_mode: inject`, and the slot the
    /// gateway consumed to authenticate the caller. Naming `authorization`
    /// under `auth_mode: gateway_key` therefore puts the caller's own
