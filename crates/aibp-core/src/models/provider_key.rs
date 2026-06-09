//! `ProviderKey` entity — managed upstream provider credential.
//!
//! A ProviderKey lets operators store an upstream provider's API key
//! (OpenAI, Anthropic, Gemini, DeepSeek, …) once and have many Models
//! reference it by id (`provider_key_id`). Rotating the key then
//! becomes a single PUT against the ProviderKey rather than rewriting
//! every Model that uses it.
//!
//! Naming intentionally aligns with the control plane's `ProviderKey`
//! table — same concept, same name. AIBP Enterprise and AIBP Cloud
//! keep the API and dashboard representation in lockstep.
//!
//! etcd path: `{prefix}/provider_keys/{uuid}`. Secondary index on
//! `display_name`.

use std::collections::HashMap;
use std::net::IpAddr;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::models::Adapter;
use crate::resource::Resource;

// `PartialEq` (not `Eq`) on `ProviderKey` because `RequestOverrides`
// carries `f64` (in `ParamConstraints`) and `serde_json::Value` (in
// `default_body_fields`), neither of which can implement `Eq` due to
// NaN / Number-equality semantics. Tests compare via `assert_eq!`
// which only needs `PartialEq`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct ProviderKey {
    /// Operator-facing label, unique within the gateway. Surfaces in
    /// the Admin API list view and in dashboard UIs that wrap this
    /// resource.
    #[schemars(length(min = 1))]
    pub display_name: String,

    /// Upstream provider's API key. The gateway receives plaintext so it
    /// can authenticate to the upstream provider. Protect the configuration
    /// store and transport accordingly.
    // `secret` is the field's former name; stored documents and callers
    // that still use it keep deserializing (schema-side acceptance lives
    // in `schema::provider_key_root_schema`). Re-serialization always
    // emits `api_key`.
    #[serde(alias = "secret")]
    #[schemars(length(min = 1))]
    pub api_key: String,

    /// Override base URL for the upstream provider. Required for custom or OpenAI-compatible providers that should not use a built-in vendor endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_base: Option<String>,

    /// Upstream provider identifier, such as `"deepseek"`, `"openai"`, or a model catalog ID. The gateway uses this value for provider-specific dispatch and base URL validation.
    #[serde(default)]
    pub provider: String,

    /// Upstream API protocol family used when provider-specific dispatch is unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<Adapter>,

    /// API surfaces this upstream serves natively, beyond the one its
    /// `adapter` already implies, and the base URL each one lives at.
    ///
    /// One upstream account often exposes more than one protocol, on
    /// different paths of the same host — an OpenAI-compatible
    /// `/v1/chat/completions` under `…/v1` and an Anthropic-compatible
    /// `/v1/messages` under `…/anthropic`, both authenticated by the same
    /// credential. `api_base` can only name one of them, so without this
    /// field every request the declared path cannot serve gets translated
    /// instead — losing whatever the target protocol carries that the
    /// canonical chat shape does not (prompt-cache breakpoints, thinking
    /// blocks). Declaring the second entry here lets each inbound protocol
    /// reach its own native path under the one credential.
    ///
    /// Each surface resolves on its own terms; see [`ProviderApis`].
    /// Surfaces this map has no key for — embeddings, audio, images,
    /// videos, files/batches/fine-tuning, rerank — always use `api_base`,
    /// exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apis: Option<ProviderApis>,

    /// Telemetry tags carried alongside the key for metric and log emission.
    #[serde(default)]
    pub telemetry_tags: TelemetryTags,

    /// Per-key request-shape overrides applied by supported provider paths before dispatch to the upstream provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<RequestOverrides>,

    /// Per-key response-shape overrides applied by provider bridges that support response transformation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<ResponseOverrides>,

    /// Inbound headers removed before passthrough forwarding.
    #[serde(
        default = "default_strip_headers",
        deserialize_with = "deserialize_normalized_strip_headers"
    )]
    pub strip_headers: Vec<String>,

    /// TLS settings for connections to this key's `api_base`. Omit to use the
    /// gateway's deployment-wide trust settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls: Option<ProviderKeyTls>,

    /// IP addresses the gateway connects to for this key's `api_base`
    /// host, instead of resolving that host through DNS. Each entry is an
    /// IPv4 or IPv6 address literal, without a port and without brackets.
    ///
    /// Use this when the upstream is reached over a private link that has
    /// no DNS entry, while the provider still requires its own hostname in
    /// the request. Only the connection target changes: the `Host` header,
    /// the HTTP/2 `:authority`, the TLS server name and the certificate
    /// check all keep using the hostname from `api_base`, and the port and
    /// scheme keep coming from `api_base` too.
    ///
    /// Several addresses are tried in the order given, as a resolver's
    /// answer would be: the next one is attempted when a connection cannot
    /// be established, which is how a private link that terminates on one
    /// address per availability zone stays reachable when one is down.
    ///
    /// Scoped to the `api_base` hostname and nothing else. An `apis` entry
    /// that serves a second protocol from the same host is reached over
    /// the same link, because it is the same hostname; one that names a
    /// different host is resolved normally. A key with no `api_base`, or
    /// whose `api_base` is already an address literal, has no hostname to
    /// override and is dispatched unchanged.
    ///
    /// Honoured on every surface that dispatches through the Provider
    /// Key's own client: chat completions, completions, embeddings,
    /// images, audio, `/v1/messages` (and `count_tokens`), `/v1/responses`,
    /// rerank, videos, the files/batches/fine-tuning surface and
    /// `/passthrough/*`. Not honoured for Amazon Bedrock or `/v1/realtime`,
    /// which connect on their own transports — the same two that
    /// `tls` does not reach.
    ///
    /// Not applicable when the gateway reaches its upstreams through a
    /// forward proxy (`HTTPS_PROXY` / `ALL_PROXY` in the gateway's
    /// environment): the proxy is given the hostname and resolves it
    /// itself, so nothing here is consulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolve_addresses: Option<Vec<IpAddr>>,

    /// Filled in by the snapshot loader from the etcd key path.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

/// The API surfaces a Provider Key can declare in [`ProviderKey::apis`].
///
/// Only surfaces whose native path the gateway can choose *instead of*
/// translating belong here — declaring one is a statement about which of
/// the two it takes. `/v1/chat/completions` is deliberately absent: every
/// path reaches it through a provider bridge at `api_base`, so there is
/// no choice to declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiSurface {
    /// OpenAI-wire `/v1/responses`.
    Responses,
    /// Anthropic-wire `/v1/messages`, and its `/count_tokens` sub-route.
    Messages,
}

/// Per-surface native entry points on one upstream.
///
/// The two surfaces resolve differently, because the evidence for them
/// differs:
///
/// - `messages` is **additive**. An `adapter: anthropic` key (or the
///   `anthropic` vendor) speaks that wire by declaration and keeps serving
///   `/v1/messages` natively whatever this map says; listing it here adds
///   the route to a key whose adapter is something else. That is the
///   DeepSeek/Zhipu shape — an OpenAI-compatible key whose vendor also
///   fronts an Anthropic-compatible path. An entry's own `base` always
///   decides WHERE the Anthropic wire lives, for the verbatim
///   passthrough and for the bridge that translates into it alike;
///   without one it is `api_base`.
/// - `responses` is **authoritative**. Once this map exists, `/v1/responses`
///   is served natively only if it is listed. The Responses API is a strict
///   superset of chat completions rather than a rename, so an
///   OpenAI-compatible endpoint serving one does not necessarily serve the
///   other, and `adapter: openai` is not evidence either way. Leaving it
///   out is how an operator says "this endpoint has no `/v1/responses`" and
///   gets the request translated to chat completions instead of 404'd
///   upstream.
///
/// With no map at all, each falls back to what the gateway inferred
/// before this field existed: `/v1/messages` from the vendor id or the
/// `anthropic` adapter, `/v1/responses` from the vendor id alone.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ProviderApis {
    /// OpenAI-wire `/v1/responses`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub responses: Option<ApiEndpoint>,

    /// Anthropic-wire `/v1/messages` (and `/v1/messages/count_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<ApiEndpoint>,
}

impl ProviderApis {
    /// The declared entry for `surface`, if any.
    pub fn get(&self, surface: ApiSurface) -> Option<&ApiEndpoint> {
        match surface {
            ApiSurface::Responses => self.responses.as_ref(),
            ApiSurface::Messages => self.messages.as_ref(),
        }
    }
}

/// One declared entry point.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct ApiEndpoint {
    /// Base URL this surface is served at. Omit when it is the same one
    /// `api_base` names — an entry with no `base` still carries the
    /// declaration that the surface exists.
    ///
    /// Deliberately NOT length-constrained, matching `api_base`. The
    /// lenient read schema keeps every constraint but the open-object
    /// one, so a `minLength` here would make an empty string skip the
    /// whole Provider Key row — and with it every model that references
    /// the key — where the same empty string on `api_base` is the
    /// control plane's documented way to clear an override. An empty
    /// value is treated as "no override" at resolution time instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
}

/// TLS settings for connections to one Provider Key's `api_base`.
///
/// Use this when a single upstream endpoint needs trust settings that
/// differ from the gateway's deployment-wide ones — typically a
/// self-hosted model endpoint whose certificate is signed by a private
/// certificate authority.
///
/// The certificate is supplied inline rather than as a file path, because
/// the endpoint is declared here rather than in the gateway's own
/// configuration file. For a certificate authority that applies to every
/// upstream, prefer the gateway's `upstream.tls.ca_file` setting.
// `Default` is written out rather than derived: a derived one would make
// `verify` false, so a `tls: {}` block — or any future code path that
// reaches for the default — would silently stop checking certificates.
// `Hash` so the data plane can key its per-key client cache on the
// settings themselves, sharing one connection pool across every Provider
// Key configured the same way.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq, Hash)]
pub struct ProviderKeyTls {
    /// PEM-encoded certificate authority certificates trusted as issuers for
    /// this endpoint, in addition to the gateway's default trust store. A
    /// bundle containing several certificates is accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca_cert: Option<String>,

    /// Whether the endpoint's certificate is verified. Setting this to `false`
    /// accepts any certificate, including one presented by an intercepting
    /// party, and is intended only for test environments.
    #[serde(default = "default_verify")]
    pub verify: bool,
}

fn default_verify() -> bool {
    true
}

impl Default for ProviderKeyTls {
    fn default() -> Self {
        Self {
            ca_cert: None,
            verify: true,
        }
    }
}

impl ProviderKeyTls {
    /// Whether this leaves the connection exactly as the deployment-wide
    /// settings would build it, so the shared client can be reused.
    pub fn is_noop(&self) -> bool {
        self.ca_cert.as_ref().is_none_or(|p| p.trim().is_empty()) && self.verify
    }
}

/// The connection-level overrides one Provider Key applies to every
/// upstream request dispatched on its behalf.
///
/// Built from the key rather than read field-by-field at the dispatch
/// sites, so the gateway's per-key client cache has one key covering
/// every input that changes how the connection is made. `Hash` for that
/// cache; two keys configured identically share one connection pool.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UpstreamConnection {
    /// Trust settings for the connection, when they differ from the
    /// gateway's deployment-wide ones.
    pub tls: Option<ProviderKeyTls>,

    /// Hostname-to-addresses overrides applied instead of DNS resolution,
    /// from `resolve_addresses`. Empty when the key sets none; each entry
    /// carries its addresses in the order they are tried.
    pub resolve: Vec<(String, Vec<IpAddr>)>,
}

impl UpstreamConnection {
    /// Whether this leaves the connection exactly as the deployment-wide
    /// settings would build it, so the shared pool can be reused.
    ///
    /// [`ProviderKey::upstream_connection`] already answers `None` in that
    /// case, but the fields are public and the constructor is not the only
    /// way to reach [`client_for_provider_key`]: a value that configures
    /// nothing must not split the connection pool, and must not lose the
    /// per-worker pool it would otherwise dispatch on.
    ///
    /// [`client_for_provider_key`]: https://docs.rs/aibp-gateway
    pub fn is_noop(&self) -> bool {
        self.resolve.is_empty() && self.tls.as_ref().is_none_or(ProviderKeyTls::is_noop)
    }
}

impl ProviderKey {
    /// The overrides this key's upstream connections are made with, or
    /// `None` when it configures none — the overwhelmingly common case,
    /// and the one that must keep sharing the gateway's connection pool.
    pub fn upstream_connection(&self) -> Option<UpstreamConnection> {
        let tls = self.tls.clone().filter(|t| !t.is_noop());
        let addresses = self
            .resolve_addresses
            .as_deref()
            .filter(|addrs| !addrs.is_empty());
        let resolve: Vec<(String, Vec<IpAddr>)> = match (addresses, self.base_hostname()) {
            (Some(addrs), Some(host)) => vec![(host, addrs.to_vec())],
            _ => Vec::new(),
        };
        if tls.is_none() && resolve.is_empty() {
            return None;
        }
        Some(UpstreamConnection { tls, resolve })
    }

    /// The hostname `api_base` dials, if it names one.
    ///
    /// Deliberately narrow. Resolving only what `api_base` names keeps the
    /// override to the endpoint the operator pointed at: a second protocol
    /// declared in `apis` on the SAME host is covered because it is the
    /// same name, and one on a different host keeps resolving normally
    /// rather than being silently redirected onto the private link.
    ///
    /// `None` for a base the gateway cannot parse as a URL, for one whose
    /// authority is an address literal, and for a key with no base at all:
    /// none of them has a name to resolve, so the connection is left
