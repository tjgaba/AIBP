//! Read handlers for `/admin/v1/api_keys` (and the former `apikeys`
//! spelling — same handlers).
//!
//! Same shape as [`crate::models_handlers`], operating on `ApiKey`
//! resources, except the responses project through [`PublicApiKey`]:
//! an explicit read-safe allowlist of fields, manually mapped, so a
//! field newly added to `ApiKey` never leaks here by default.

use aibp_core::resource::ResourceEntry;
use aibp_core::ApiKey;
use axum::extract::{Path, State};
use axum::Json;
use serde::Serialize;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

#[derive(Debug, Clone, Serialize)]
pub struct PublicApiKey {
    pub key_hash: String,
    pub allowed_models: Vec<String>,
    /// Shown whenever the stored key carries it, because an array here —
    /// `[]` included — decides access on its own and `allowed_models` is
    /// ignored, so an operator reading only the names would misread the
    /// key's ACL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_model_ids: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_limit: Option<aibp_core::models::RateLimit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_access: Option<aibp_core::models::McpAccess>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_agents: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub disabled: bool,
}

impl From<ApiKey> for PublicApiKey {
    fn from(value: ApiKey) -> Self {
        Self {
            key_hash: value.key_hash,
