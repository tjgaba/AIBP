//! Read handlers for `/admin/v1/provider_keys`: list and get-by-id,
//! same shape as [`crate::models_handlers`].

use aibp_core::resource::ResourceEntry;
use aibp_core::ProviderKey;
use axum::extract::{Path, State};
use axum::Json;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

pub async fn list_provider_keys(
    _auth: AdminAuth,
    State(state): State<AdminState>,
) -> Result<Json<Vec<ResourceEntry<ProviderKey>>>, AdminError> {
    let entries = state.store.list_provider_keys().await?;
    Ok(Json(entries))
