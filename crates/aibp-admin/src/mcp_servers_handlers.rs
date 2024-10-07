//! Read handlers for `/admin/v1/mcp_servers`: list and get-by-id,
//! same shape as [`crate::models_handlers`]. Name constraints (no
//! reserved `__` tool-namespace separator, no trailing `_`, and — on
//! the write path only — no `*`) live in the canonical schema,
//! enforced on every declarative write path.

use aibp_core::resource::ResourceEntry;
use aibp_core::McpServer;
use axum::extract::{Path, State};
use axum::Json;

use crate::auth::AdminAuth;
use crate::error::AdminError;
use crate::state::AdminState;

pub async fn list_mcp_servers(
    _auth: AdminAuth,
    State(state): State<AdminState>,
) -> Result<Json<Vec<ResourceEntry<McpServer>>>, AdminError> {
