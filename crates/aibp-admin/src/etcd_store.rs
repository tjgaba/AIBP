//! etcd-backed [`ConfigStore`] — read-only.
//!
//! Resources reach etcd through the declarative paths (the control
//! plane or direct etcd writes); this store only reads them back for
//! the admin GET surface. Values are entity-value JSON (not the full
//! `ResourceEntry`) at `{prefix}/{kind}/{id}` — the same layout
//! `aibp-etcd::loader` parses. The ResourceEntry wrapper is
//! reconstructed on read from etcd's own `mod_revision`.
//!
//! Data layout:
//! ```text
//! /aibp/
//!   models/
//!     <uuid>  → { "name": "...", "model": "...", "provider_config": {...}, ... }
//!   api_keys/
//!     <uuid>  → { "key_hash": "...", "allowed_models": [...], ... }
//! ```
//!
//! Production wires this in `aibp-server`'s bootstrap; tests that want
//! deterministic behaviour continue to use [`crate::InMemoryStore`].

use aibp_core::resource::ResourceEntry;
use aibp_core::{
    A2aAgent, ApiKey, CachePolicy, Guardrail, McpServer, Model, ObservabilityExporter,
    PassthroughRoute, ProviderKey,
};
use aibp_etcd::{kv_client, CallError, LazyEtcdClient};
use etcd_client::GetOptions;
use serde::de::DeserializeOwned;
use std::sync::Arc;
use std::time::Duration;

use crate::store::{ConfigStore, StoreError};

/// Subkey segments used under the configured prefix. Mirrored in
/// `aibp-etcd`'s loader so the two paths agree at the byte level.
pub const MODELS_SUBKEY: &str = "models";
pub const APIKEYS_SUBKEY: &str = "api_keys";
pub const PROVIDER_KEYS_SUBKEY: &str = "provider_keys";
pub const GUARDRAILS_SUBKEY: &str = "guardrails";
pub const CACHE_POLICIES_SUBKEY: &str = "cache_policies";
pub const OBSERVABILITY_EXPORTERS_SUBKEY: &str = "observability_exporters";
pub const MCP_SERVERS_SUBKEY: &str = "mcp_servers";
pub const A2A_AGENTS_SUBKEY: &str = "a2a_agents";
pub const PASSTHROUGH_ROUTES_SUBKEY: &str = "passthrough_routes";

pub struct EtcdConfigStore {
    /// The connection, dialled on the first read that needs it. Its KV
    /// sub-client carries the gateway's raised gRPC decode limit, which
    /// `Client::get` would not: that reads through a sub-client keeping
    /// tonic's 4 MiB default, which a full configuration set outgrows.
    ///
    /// Lazy for the same reason the config provider is: with etcd
    /// credentials configured, dialling at boot made an unreachable etcd
    /// end the process instead of being waited out.
    client: Arc<LazyEtcdClient>,
    prefix: String,
    /// `etcd.request_timeout_ms`, applied per call. `None` — the default
    /// — leaves the reads unbounded, which is what they were before the
    /// key was wired to anything.
    request_timeout: Option<Duration>,
}

impl std::fmt::Debug for EtcdConfigStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EtcdConfigStore")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

impl EtcdConfigStore {
    pub fn new(
        client: Arc<LazyEtcdClient>,
        prefix: impl Into<String>,
        request_timeout: Option<Duration>,
    ) -> Self {
        let prefix = prefix.into().trim_end_matches('/').to_string();
        Self {
            client,
            prefix,
            request_timeout,
        }
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Full key for a single entity: `{prefix}/{kind}/{id}`.
    pub(crate) fn key_for(&self, kind: &str, id: &str) -> String {
        format!("{}/{}/{}", self.prefix, kind, id)
    }

    /// Trailing-slash form used on prefix scans.
    pub(crate) fn range_prefix(&self, kind: &str) -> String {
        format!("{}/{}/", self.prefix, kind)
    }

    /// Extract the id segment given we already know which kind-prefix was used.
    pub(crate) fn id_from_key<'a>(&self, full_key: &'a str, kind: &str) -> Option<&'a str> {
        let needle = format!("{}/{}/", self.prefix, kind);
        full_key.strip_prefix(&needle)
    }

    /// One read against etcd, on this store's own connection — separate
    /// from the config provider's, so neither queues behind the other's
    /// connect (`aibp-server` builds the two deliberately). Each
    /// recovers on its own, and this is where that happens for the admin
    /// side.
    ///
