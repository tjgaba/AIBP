//! [`FileManagedStore`] — the [`ConfigStore`] the admin listener uses
//! when the gateway loads its resources from a file
//! (`resources_file` in config.yaml) instead of etcd.
//!
//! Reads are served from the live snapshot (the same one the proxy
//! reads), so `GET` lists / gets reflect the loaded file — including
//! SIGHUP reloads — without a second storage backend. The admin surface
//! is read-only by construction: the resource write endpoints were
//! removed together with the Admin API write path, so this store only
//! ever answers gets and lists. Resources change by editing the file
//! and sending SIGHUP.

use aibp_core::resource::Resource;
use aibp_core::resource::ResourceEntry;
use aibp_core::snapshot::{ResourceTable, SnapshotHandle};
use aibp_core::{
    A2aAgent, AibpSnapshot, ApiKey, CachePolicy, Guardrail, McpServer, Model,
    ObservabilityExporter, PassthroughRoute, ProviderKey,
};

use crate::store::{ConfigStore, StoreError};

/// Read-only [`ConfigStore`] over the file-loaded snapshot.
pub struct FileManagedStore {
    snapshot: SnapshotHandle<AibpSnapshot>,
}

impl FileManagedStore {
    pub fn new(snapshot: SnapshotHandle<AibpSnapshot>) -> Self {
        Self { snapshot }
    }

    fn get_from<T: Resource + Clone>(
        &self,
        table: fn(&AibpSnapshot) -> &ResourceTable<T>,
        id: &str,
    ) -> Option<ResourceEntry<T>> {
        table(&self.snapshot.load())
            .get_by_id(id)
            .map(|e| (*e).clone())
