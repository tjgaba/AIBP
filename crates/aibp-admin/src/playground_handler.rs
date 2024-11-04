//! `POST /playground/chat/completions` — in-process proxy to the chat
//! completions surface.
//!
//! The playground endpoint accepts any request carrying a *proxy* API key
//! (not an admin key) and forwards it to `/v1/chat/completions` through
//! the proxy router so the full middleware stack runs (auth, rate limit,
//! bridge, guardrails). Because both routers live in the same process,
//! the request does not touch the network — it is dispatched via
//! `tower::ServiceExt::oneshot` on the proxy `Router`.
//!
//! If the admin server was started without a wired proxy router (e.g. in
//! unit tests that only exercise the admin surface), the endpoint returns
//! `501 Not Implemented`.

use axum::body::Body;
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::response::{IntoResponse, Response};
use tower::ServiceExt;

use crate::state::AdminState;

pub async fn playground_chat_completions(
    State(state): State<AdminState>,
    req: Request<Body>,
) -> Response {
    let Some(proxy) = state.proxy_router.clone() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            axum::Json(serde_json::json!({
                "error_msg": "playground not wired: proxy router not configured"
            })),
        )
            .into_response();
    };

    // Rewrite the URI to the proxy's own path so the proxy router can
    // match it — the client POSTed to `/playground/chat/completions` but
    // the proxy listens on `/v1/chat/completions`.
    let (mut parts, body) = req.into_parts();
    parts.uri = "/v1/chat/completions".parse().unwrap_or(parts.uri.clone());
    let forwarded = Request::from_parts(parts, body);

    match proxy.oneshot(forwarded).await {
        Ok(resp) => resp,
        Err(infallible) => match infallible {},
    }
}

#[cfg(test)]
mod tests {

    use aibp_core::resource::ResourceEntry;
    use aibp_core::snapshot::SnapshotHandle;
    use aibp_core::{AdminConfig, AibpSnapshot, ApiKey, Model, ProxyConfig};
    use aibp_gateway::Hub;
    use aibp_provider_openai::OpenAiBridge;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use axum::Router;
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::{build_router, AdminState, InMemoryStore};
    use aibp_proxy::ProxyState;

    fn admin_cfg() -> AdminConfig {
        AdminConfig {
            enabled: true,
            addr: "127.0.0.1:0".into(),
            admin_keys: vec!["admin-key".into()],
            tls: None,
        }
