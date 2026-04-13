//! End-to-end test of an OpenAPI-backed server behind the MCP gateway: a real
//! REST API (axum, ephemeral port) is registered as a `type: openapi`
//! `mcp_server`, and a real rmcp client drives the gateway's `/mcp` endpoint.
//!
//! Pins the issue-level acceptance criteria at the crate boundary:
//! - `tools/list` exposes one namespaced tool per spec operation with the
//!   generated input schema;
//! - `tools/call` executes the REST request — path substitution, query
//!   parameters, JSON body, and the gateway-held credential (never supplied
//!   by the agent);
//! - a non-2xx response and an argument mistake surface as tool-level errors
//!   (`isError: true`), not protocol errors.

use std::collections::HashMap;
use std::net::SocketAddr;

use aibp_core::{AibpSnapshot, McpServer, ResourceEntry};
use aibp_mcp::{streamable_http_service, McpGateway};
use axum::extract::{Path, Query};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::Json;
use rmcp::model::{CallToolRequestParams, CallToolResult};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::ServiceExt;
use serde_json::{json, Value};

/// The bearer token the gateway holds for the fake ERP API. The REST handlers
/// 401 without it, proving the credential is injected gateway-side.
const ERP_TOKEN: &str = "tok-erp-123";

/// The custom API-key header (and key) for the second, `api_key`-mode server.
const INVENTORY_HEADER: &str = "x-inventory-key";
const INVENTORY_KEY: &str = "inv-key-456";

async fn serve(app: axum::Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    addr
}

/// A fake ERP REST API: bearer-authenticated echo endpoints.
async fn spawn_erp_api() -> SocketAddr {
    fn authed(headers: &HeaderMap) -> bool {
        headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v == format!("Bearer {ERP_TOKEN}"))
    }

    let app = axum::Router::new()
        .route(
            "/v1/items/:id",
            get(
                |headers: HeaderMap,
                 Path(id): Path<String>,
                 Query(q): Query<HashMap<String, String>>| async move {
                    if !authed(&headers) {
                        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "no auth"})))
                            .into_response();
                    }
                    Json(json!({ "id": id, "query": q })).into_response()
                },
            ),
        )
        .route(
            "/v1/orders",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                if !authed(&headers) {
                    return (StatusCode::UNAUTHORIZED, Json(json!({"error": "no auth"})))
                        .into_response();
                }
                Json(json!({ "created": body })).into_response()
            }),
        )
        .route(
            "/v1/fail",
            get(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "boom") }),
        );
    serve(app).await
}

/// The ERP API's OpenAPI document, as the control plane would materialize it.
fn erp_spec() -> Value {
    json!({
        "openapi": "3.0.0",
        "info": { "title": "ERP", "version": "1.0.0" },
        "paths": {
            "/items/{id}": {
                "get": {
                    "operationId": "getItem",
                    "summary": "Fetch one item",
                    "parameters": [
                        { "name": "id", "in": "path", "required": true,
                          "schema": { "type": "integer" } },
                        { "name": "verbose", "in": "query",
                          "schema": { "type": "boolean" } }
                    ]
                }
            },
            "/orders": {
                "post": {
                    "operationId": "createOrder",
                    "requestBody": {
                        "required": true,
                        "content": { "application/json": { "schema": {
                            "type": "object",
                            "properties": { "note": { "type": "string" } },
                            "required": ["note"]
                        } } }
                    }
                }
            },
