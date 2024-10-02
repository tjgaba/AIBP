//! Read handlers for `/admin/v1/cache_policies`: list and get-by-id,
//! same shape as [`crate::models_handlers`].

use aibp_core::resource::ResourceEntry;
use aibp_core::CachePolicy;
use axum::extract::{Path, State};
use axum::Json;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

pub async fn list_cache_policies(
    _auth: AdminAuth,
    State(state): State<AdminState>,
) -> Result<Json<Vec<ResourceEntry<CachePolicy>>>, AdminError> {
    let entries = state.store.list_cache_policies().await?;
    Ok(Json(entries))
