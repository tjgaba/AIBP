//! [`ConfigStore`] — the read-only storage abstraction every admin
//! handler reads through. Writes left the trait when the Admin API
//! write path was removed; resources are written declaratively
//! (resources file or etcd) and this layer only serves them back.
//!
//! Production wires the etcd-backed or file-snapshot implementation;
//! tests use [`InMemoryStore`], which keeps `#[cfg(test)]` inherent
//! write methods for seeding.

use aibp_core::resource::ResourceEntry;
use aibp_core::{
    A2aAgent, ApiKey, CachePolicy, Guardrail, McpServer, Model, ObservabilityExporter,
    PassthroughRoute, ProviderKey,
};
use dashmap::DashMap;
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("store backend failure: {0}")]
    Backend(String),
}

// `async_trait` macro is what makes `dyn ConfigStore` trait objects
// compile — bare `async fn` in traits isn't dyn-compatible today.
#[async_trait::async_trait]
pub trait ConfigStore: Send + Sync + 'static {
    async fn get_model(&self, id: &str) -> Result<Option<ResourceEntry<Model>>, StoreError>;
    async fn list_models(&self) -> Result<Vec<ResourceEntry<Model>>, StoreError>;

    async fn get_apikey(&self, id: &str) -> Result<Option<ResourceEntry<ApiKey>>, StoreError>;
    async fn list_apikeys(&self) -> Result<Vec<ResourceEntry<ApiKey>>, StoreError>;

    async fn get_provider_key(
        &self,
        id: &str,
    ) -> Result<Option<ResourceEntry<ProviderKey>>, StoreError>;
    async fn list_provider_keys(&self) -> Result<Vec<ResourceEntry<ProviderKey>>, StoreError>;

    async fn get_guardrail(&self, id: &str)
        -> Result<Option<ResourceEntry<Guardrail>>, StoreError>;
    async fn list_guardrails(&self) -> Result<Vec<ResourceEntry<Guardrail>>, StoreError>;

    async fn get_cache_policy(
        &self,
        id: &str,
    ) -> Result<Option<ResourceEntry<CachePolicy>>, StoreError>;
    async fn list_cache_policies(&self) -> Result<Vec<ResourceEntry<CachePolicy>>, StoreError>;

    async fn get_observability_exporter(
        &self,
        id: &str,
    ) -> Result<Option<ResourceEntry<ObservabilityExporter>>, StoreError>;
    async fn list_observability_exporters(
        &self,
    ) -> Result<Vec<ResourceEntry<ObservabilityExporter>>, StoreError>;

    async fn get_mcp_server(
        &self,
        id: &str,
    ) -> Result<Option<ResourceEntry<McpServer>>, StoreError>;
    async fn list_mcp_servers(&self) -> Result<Vec<ResourceEntry<McpServer>>, StoreError>;

    async fn get_a2a_agent(&self, id: &str) -> Result<Option<ResourceEntry<A2aAgent>>, StoreError>;
    async fn list_a2a_agents(&self) -> Result<Vec<ResourceEntry<A2aAgent>>, StoreError>;

    async fn get_passthrough_route(
        &self,
        id: &str,
    ) -> Result<Option<ResourceEntry<PassthroughRoute>>, StoreError>;
    async fn list_passthrough_routes(
        &self,
    ) -> Result<Vec<ResourceEntry<PassthroughRoute>>, StoreError>;
}

/// In-memory store. Thread-safe via DashMap; mainly used by tests, but
/// also a viable fallback for single-process development runs.
#[derive(Debug, Default)]
pub struct InMemoryStore {
    models: DashMap<String, ResourceEntry<Model>>,
    apikeys: DashMap<String, ResourceEntry<ApiKey>>,
    provider_keys: DashMap<String, ResourceEntry<ProviderKey>>,
    guardrails: DashMap<String, ResourceEntry<Guardrail>>,
    cache_policies: DashMap<String, ResourceEntry<CachePolicy>>,
    observability_exporters: DashMap<String, ResourceEntry<ObservabilityExporter>>,
    mcp_servers: DashMap<String, ResourceEntry<McpServer>>,
    a2a_agents: DashMap<String, ResourceEntry<A2aAgent>>,
    passthrough_routes: DashMap<String, ResourceEntry<PassthroughRoute>>,
}

impl InMemoryStore {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

#[async_trait::async_trait]
impl ConfigStore for InMemoryStore {
