//! `GET /v1/models` — OpenAI-compatible model listing.
//!
//! Returns the subset of Models in the current snapshot that the
//! authenticated ApiKey is permitted to use. The response shape
//! matches the OpenAI `/v1/models` contract so any client that uses
//! `client.models.list()` sees the models available to it.
//!
//! The listing is defined as *the names a caller may put in a request's
//! `model` field*, so every dispatch shape qualifies: direct models and
//! the virtual aliases (routing / semantic / ensemble) alike. A Model
//! Group is the stable public entry point its operator intends callers
//! to use, and the same key→model ACL that authorizes the request
//! decides whether it appears here.
//!
//! Each Model surfaces as:
//! ```json
//! {
//!   "id":       "<model.name>",
//!   "object":   "model",
//!   "created":  <unix seconds>,
//!   "owned_by": "<provider>"
//! }
//! ```
//!
//! The wrapping list object follows OpenAI's `ListResponse` envelope:
//! ```json
//! { "object": "list", "data": [ ... ] }
//! ```

use axum::extract::State;
use axum::response::IntoResponse;
use axum::Json;
use serde::Serialize;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::auth::AuthenticatedKey;
use crate::state::ProxyState;

/// A single model entry in the `/v1/models` response.
#[derive(Debug, Serialize)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: String,
}

/// OpenAI-style list envelope.
#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

pub async fn list_models(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    method: axum::http::Method,
    request_id: Option<axum::Extension<crate::request_id::RequestId>>,
) -> axum::response::Response {
    let started = std::time::Instant::now();
    let response = model_list(&state, &auth).into_response();
    crate::reject::emit_unrouted_access_log(
        method.as_str(),
        "/v1/models",
        request_id
            .as_ref()
            .map(|r| r.0 .0.as_str())
            .unwrap_or_default(),
        Some(&auth.entry.id),
        response.status().as_u16(),
        started,
    );
    crate::reject::record_undispatched(
        &state,
        "/v1/models",
        crate::request_metrics::Caller::new(&auth),
        response.status().as_u16(),
        started,
    );
    response
}

fn model_list(state: &ProxyState, auth: &AuthenticatedKey) -> Json<ModelList> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let snapshot = state.snapshot.load();

    // Collect every model name a caller can request. Wildcard aliases
    // (`provider/*`) are patterns rather than concrete ids, so they're the one
    // exclusion. Then filter to what the authenticated key may access.
    let all_names: Vec<String> = snapshot
        .models
        .entries()
        .into_iter()
        .filter(|e| !e.value.display_name.contains('*'))
        .map(|e| e.value.display_name.clone())
        .collect();

    let api_key = auth.key();
    let permitted: Vec<&str> =
        api_key.accessible_models(&snapshot, all_names.iter().map(|s: &String| s.as_str()));

    let mut data: Vec<ModelObject> = permitted
        .into_iter()
        .map(|name| {
            // owner = provider name if we can resolve it, otherwise "aibp".
            let owned_by = snapshot
                .models
                .get_by_name(name)
                .and_then(|e| e.value.provider.as_ref().cloned())
                .unwrap_or_else(|| "aibp".to_string());

            ModelObject {
                id: name.to_string(),
                object: "model",
                created: now,
                owned_by,
            }
        })
        .collect();

    // Stable ordering so clients see a deterministic list.
    data.sort_by(|a, b| a.id.cmp(&b.id));

    Json(ModelList {
        object: "list",
        data,
    })
}

#[cfg(test)]
mod tests {

    use aibp_core::resource::ResourceEntry;
    use aibp_core::snapshot::SnapshotHandle;
    use aibp_core::{AibpSnapshot, ApiKey, Model, ProxyConfig};
    use aibp_gateway::Hub;
    use aibp_provider_openai::OpenAiBridge;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use axum::Router;
    use std::sync::Arc;

