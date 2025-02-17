//! Shared axum state for every admin handler.
//!
//! Holds:
//! - the bootstrap-config-provided `admin_keys` (auth)
//! - the `ConfigStore` trait object (CRUD backend)
//! - a `SnapshotHandle` for authenticated operator-health handlers
//!
//! The store is held behind an `Arc<dyn ConfigStore>` so production can
//! wire an etcd-backed impl and tests can use `InMemoryStore` via the
//! same type.

use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AdminConfig, AibpSnapshot};
use aibp_etcd::WatchStatus;
use aibp_proxy::{HealthTracker, LivezState, ModelRuntimeStatusTracker};
use axum::Router;
use std::sync::Arc;

use crate::store::ConfigStore;

#[derive(Clone)]
pub struct AdminState {
    pub snapshot: SnapshotHandle<AibpSnapshot>,
    pub admin_keys: Arc<[String]>,
    pub store: Arc<dyn ConfigStore>,
    /// Shared in-process health tracker from the proxy. Used by the
    /// `/admin/v1/health` endpoint to report per-model health status.
    pub health_tracker: Option<Arc<HealthTracker>>,
    /// Shared in-process runtime status tracker from the proxy. Used by
    /// `/admin/v1/models/status` to report direct-model runtime state.
    pub runtime_status_tracker: Option<Arc<ModelRuntimeStatusTracker>>,
    /// Watch supervisor's freshness state. When wired, the
    /// `/admin/v1/health` endpoint includes etcd revision +
    /// snapshot age so operators can detect a frozen / wedged config
    /// stream that would otherwise let the gateway serve a stale
