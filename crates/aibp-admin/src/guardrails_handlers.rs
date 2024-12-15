//! Read handlers for `/admin/v1/guardrails`: list and get-by-id,
//! same shape as [`crate::models_handlers`].

use aibp_core::resource::ResourceEntry;
use aibp_core::Guardrail;
use axum::extract::{Path, State};
use axum::Json;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

pub async fn list_guardrails(
    _auth: AdminAuth,
    State(state): State<AdminState>,
) -> Result<Json<Vec<ResourceEntry<Guardrail>>>, AdminError> {
    let entries = state.store.list_guardrails().await?;
    Ok(Json(entries))
}
