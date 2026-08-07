//! Runtime per-model status: the render shared by
//! `GET /admin/v1/models/status` (admin listener) and
//! `GET /status/models` (metrics/status listener).

use axum::extract::State;
use axum::Json;
use serde::Serialize;
use std::time::Duration;

use aibp_core::resource::ResourceEntry;
use aibp_core::Model;
use aibp_proxy::{ModelRuntimeStatusTracker, RuntimeStatus, RuntimeStatusSnapshot};

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Direct,
    Routing,
    Ensemble,
    Semantic,
}

#[derive(Debug, Serialize)]
pub struct ModelStatusView {
    pub id: String,
    pub display_name: String,
    pub kind: ModelKind,
    #[serde(flatten)]
    pub details: RuntimeStatusSnapshot,
}

pub async fn get_models_status(
    _auth: AdminAuth,
    State(state): State<AdminState>,
) -> Result<Json<Vec<ModelStatusView>>, AdminError> {
