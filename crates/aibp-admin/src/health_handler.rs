//! `GET /admin/v1/health` — per-model health status.
//!
//! Returns the health level for every Model currently in the snapshot,
//! enriched with live failure counters from the in-process
//! [`aibp_proxy::HealthTracker`]. If no tracker is wired the endpoint
//! still returns all models with level 0 (Healthy).
//!
//! Response shape:
//! ```json
//! {
//!   "status": "ok",
//!   "models": [
//!     {"id": "m-uuid", "name": "my-gpt4", "health": 0},
//!     {"id": "m-uuid-2", "name": "claude", "health": 1}
//!   ],
//!   "config": {
//!     "snapshot_revision": 1234567,
//!     "snapshot_age_seconds": 5
//!   }
//! }
//! ```
//!
//! **Health levels**:
//! - `0` — Healthy (no recent failures)
//! - `1` — Degraded (4–7 consecutive upstream failures)
//! - `2` — Down (8+ consecutive upstream failures)
//!
//! The `config` block surfaces the etcd watch supervisor's freshness
//! state — without it a wedged watch can let the gateway serve a
//! frozen snapshot for hours while still reporting healthy. See
//! issue #114. The block is omitted when the supervisor isn't wired
//! (legacy / test deployments).

use axum::extract::State;
use axum::Json;
use serde::Serialize;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

#[derive(Debug, Serialize)]
pub struct ModelHealth {
    pub id: String,
    pub name: String,
    /// Numeric health level: 0 = Healthy, 1 = Degraded, 2 = Down.
    pub health: u8,
}

/// Etcd watch supervisor freshness, surfaced so operators can detect
/// a wedged config stream. `snapshot_age_seconds` is `None` before the
/// supervisor's first apply (boot) — the JSON serialises that as
/// `null`, distinct from `0` (just-applied).
#[derive(Debug, Serialize)]
pub struct ConfigStatus {
    /// Highest etcd revision currently reflected in the snapshot. Zero
    /// before first apply.
    pub snapshot_revision: i64,
    /// Wall-clock seconds since the supervisor last applied an event.
    /// `null` when the supervisor has not yet completed its first
    /// cycle — a fresh boot before etcd is reachable. A large value
    /// (e.g. > 300) suggests a stalled watch.
    pub snapshot_age_seconds: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    /// Aggregate health summary — `"ok"`, `"degraded"`, or `"unhealthy"`,
    /// derived from per-model health (`models[].health`) and config
    /// freshness (`config`). See [`aggregate_status`]. `models[].health`
    /// and `config` remain the per-dimension detail.
    pub status: &'static str,
    pub models: Vec<ModelHealth>,
    /// Etcd watch supervisor freshness. Omitted when the supervisor
    /// isn't wired into AdminState.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config: Option<ConfigStatus>,
}

/// A snapshot older than this (or never applied) means the etcd watch is
