//! End-to-end test of [`RmcpBridge`] against a *real* MCP server.
//!
//! No mock transport: we stand up an actual `rmcp` Streamable HTTP server
//! (an "echo" tool) on an ephemeral port, nested in axum, and drive it through
//! the public `McpBridge` surface over real HTTP — the same path a production
//! upstream takes. Two contracts are pinned:
//!   1. `initialize` → `tools/list` → `tools/call` round-trips correctly.
//!   2. The gateway-held Bearer is sent to the upstream (and its absence is
//!      rejected), per the MCP authorization no-passthrough model.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use aibp_mcp::{EphemeralBridge, McpBridge, McpUpstream, OAuthClientConfig, RmcpBridge};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerInfo, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData, RoleServer, ServerHandler};

/// A minimal real MCP server exposing one tool, `echo`, that returns its
/// `text` argument back as a text content block.
#[derive(Clone, Default)]
struct EchoServer;

impl ServerHandler for EchoServer {
    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"],
        });
        let schema_obj = schema.as_object().expect("schema is an object").clone();
        let tool = Tool::new("echo", "Echo back the provided text", schema_obj);
        Ok(ListToolsResult::with_all_items(vec![tool]))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        if request.name != "echo" {
            return Err(ErrorData::invalid_params(
                format!("unknown tool: {}", request.name),
                None,
            ));
        }
        let text = request
            .arguments
            .as_ref()
            .and_then(|m| m.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        // A `sleep` argument lets the timeout test drive a slow upstream.
        if text == "sleep" {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
        Ok(CallToolResult::success(vec![ContentBlock::text(text)]).into())
    }

    fn get_info(&self) -> ServerInfo {
        let mut info = ServerInfo::default();
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info
    }
}

/// Reject any request whose `Authorization` header is not `Bearer <expected>`,
/// when an expected token is configured. Lets the test assert that the
/// gateway-held credential actually reaches the upstream on every request.
async fn require_bearer(
    axum::extract::State(expected): axum::extract::State<Option<String>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if let Some(expected) = expected.as_deref() {
        let presented = request
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        if presented != Some(&format!("Bearer {expected}")) {
            return (axum::http::StatusCode::UNAUTHORIZED, "missing bearer").into_response();
        }
    }
    next.run(request).await
}

/// Exact-header gate for the richer auth types: reject any request that does
/// not carry `name: expected` with a `401`. `www_authenticate` toggles the
/// `WWW-Authenticate` challenge on the rejection — the rmcp client maps a 401
/// with and without the challenge to two different error shapes, and the
/// token-invalidation path must handle both.
#[derive(Clone)]
struct RequiredHeader {
    name: &'static str,
    expected: String,
    www_authenticate: bool,
}

async fn require_exact_header(
    axum::extract::State(required): axum::extract::State<RequiredHeader>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let presented = request
        .headers()
        .get(required.name)
        .and_then(|v| v.to_str().ok());
    if presented != Some(required.expected.as_str()) {
        let mut response =
            (axum::http::StatusCode::UNAUTHORIZED, "credential rejected").into_response();
        if required.www_authenticate {
            response.headers_mut().insert(
                axum::http::header::WWW_AUTHENTICATE,
                axum::http::HeaderValue::from_static("Bearer realm=\"mcp\""),
            );
        }
        return response;
    }
