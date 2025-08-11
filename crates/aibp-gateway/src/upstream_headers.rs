//! The one place outbound headers that are **not** owned by the gateway get
//! added to a standard-protocol upstream request.
//!
//! Two operator-facing features share this pipeline, in this order:
//!
//! 1. `request.default_headers` — static headers the ProviderKey injects,
//!    with `${...}` request-context variables rendered per request
//!    (AIBP-Cloud#1112).
//! 2. `request.forward_client_headers` — inbound client headers matching an
//!    operator-configured allowlist, forwarded verbatim
//!    (AIBP-Cloud#1167).
//!
//! **`default_headers` defers to the gateway; `forward_client_headers`
//! does not.** Every caller inserts its own bridge-owned headers (auth,
//! `content-type`, `x-aibp-request-id`, streaming `accept`) into the
//! `HeaderMap` *first*, and the `default_headers` merge declines a name
//! that is already present — a static operator value never displaces the
//! gateway's own. A FORWARDED CLIENT header does displace it, because the
//! operator named that header on this specific upstream and the slot they
//! most often name is the credential one: handing an internal service the
//! caller's own `Authorization` in place of the gateway's is the whole
//! reason the field exists. `insert` rather than `append`, so exactly one
//! credential reaches the wire and the upstream never picks between two
//! (the #411 shape). Between the two operator features, `default_headers`
//! resolves first, so an operator's static header beats a client header of
//! the same name — everywhere but a credential slot, where the forward is
//! the whole reason the field exists and takes the slot from the static
//! entry too.
//!
//! What can never be forwarded is narrow and lives in
//! `aibp_core::forwarded_headers`: the transport slots whose forwarding
//! breaks the exchange, the gateway's own `x-aibp-*` namespace, and — on
//! this pipeline, which REBUILDS the outbound message — the headers that
//! describe a body the gateway re-serializes or a response shape it
//! parses.
//!
//! Before #1167 the standard endpoints rebuilt the outbound header set from
//! scratch and dropped every client header — the default this module
//! preserves. `/passthrough/*` is the opposite policy (forward everything
//! except `pk.strip_headers`) and does not use this pipeline; there
//! `forward_client_headers` overrides the strip instead.

use std::collections::HashSet;

use aibp_core::{HeaderVars, RequestOverrides};
use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};

/// Whether a client's copy of a header may be forwarded by this pipeline.
///
/// Re-exported from `aibp-core`, which owns the criterion so that every
/// surface — `/v1/*`, MCP, and `/passthrough/*` — answers it alike.
pub use aibp_core::{client_header_forwardable, header_forward_blocked};

/// The authenticated caller's non-secret identity, resolved once per
/// request so `${request.api_key.*}` templates can name it.
///
/// Deliberately holds identifiers and the operator-typed key label only.
/// The plaintext bearer and its hash are not here and must not be added:
/// this struct is the whole reachable surface of the caller from a
/// header template.
#[derive(Debug, Clone, Default)]
pub struct CallerIdentity {
    pub api_key_id: String,
    pub api_key_name: Option<String>,
    pub team_id: Option<String>,
    pub user_id: Option<String>,
    /// Display name of the member `user_id` names, for the `user_name`
    /// metric label (AIBP-Cloud#1455), resolved by
    /// [`aibp_core::KeyOwnerNames`] — the one rule every telemetry label
    /// and gauge-liveness check shares.
    ///
    /// NOT a header-template variable: `HEADER_TEMPLATE_VARS` lists the
    /// four `request.api_key.*` keys, and `HeaderVars::resolve` matches
    /// them one by one — this is not among them.
    pub user_name: Option<String>,
    /// The request's effective cost-attribution tags
    /// ([`aibp_core::KeyOwnerNames::effective_tags`]). Not a header-template
    /// variable either.
    pub tags: std::sync::Arc<aibp_core::Tags>,
}

impl CallerIdentity {
    /// Read the identity off the authenticated key's snapshot entry, the
    /// owner names resolved for it and the effective tags resolved from
    /// both ([`aibp_core::KeyOwnerNames::effective_tags`]).
    pub fn from_entry(
        entry: &aibp_core::ResourceEntry<aibp_core::ApiKey>,
        owner: &aibp_core::KeyOwnerNames,
        tags: std::sync::Arc<aibp_core::Tags>,
    ) -> Self {
        Self {
            api_key_id: entry.id.clone(),
            api_key_name: entry.value.display_name.clone(),
            team_id: entry.value.team_id.clone(),
            user_id: entry.value.user_id.clone(),
            user_name: owner.user_name(&entry.value).map(str::to_owned),
            tags,
        }
    }
}

/// Everything the header pipeline reads for one upstream call.
///
/// A default-constructed context adds nothing, which is what the paths
/// with no operator config and no client request behind them want.
#[derive(Debug, Clone, Copy, Default)]
pub struct UpstreamHeaderContext<'a> {
    /// The ProviderKey's `request` block, source of both `default_headers`
    /// and `forward_client_headers`.
    pub overrides: Option<&'a RequestOverrides>,
    /// Values for `${...}` references in `default_headers`.
    pub vars: HeaderVars<'a>,
    /// The inbound request's headers, source for `forward_client_headers`.
    /// `None` where a call has no client request behind it (a background
    /// poll of an async job, a semantic-routing embedding lookup) — those
    /// requests forward nothing.
    pub client_headers: Option<&'a HeaderMap>,
    /// Header names THIS surface owns, which the shared lists cannot know
    /// about. `/v1/realtime` opens its own WebSocket, so the caller's
    /// `sec-websocket-*` slots describe the connection the caller opened
    /// and one of them carries the caller's own gateway key.
    pub surface_blocked: &'a [&'a str],
}

impl<'a> UpstreamHeaderContext<'a> {
    /// Context for a call with no request-context variables and no client
    /// headers to forward — only static `default_headers` apply.
    pub fn from_overrides(overrides: Option<&'a RequestOverrides>) -> Self {
        Self {
            overrides,
            ..Self::default()
        }
    }

    pub fn with_vars(mut self, vars: HeaderVars<'a>) -> Self {
        self.vars = vars;
        self
    }

    pub fn with_client_headers(mut self, headers: &'a HeaderMap) -> Self {
        self.client_headers = Some(headers);
        self
    }

    /// Names this surface refuses on top of the shared lists — see
    /// [`UpstreamHeaderContext::surface_blocked`].
    pub fn with_surface_blocked(mut self, blocked: &'a [&'a str]) -> Self {
        self.surface_blocked = blocked;
        self
    }
}

/// Resolve the operator-configured headers for one upstream call: rendered
/// `default_headers` first, then the client headers the allowlist admits.
