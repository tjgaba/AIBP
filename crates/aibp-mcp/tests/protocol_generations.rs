//! Two-generation contract tests for the downstream `/mcp` surface after the
//! rmcp 3.x upgrade: the stateless MCP `2026-07-28` revision and the legacy
//! Streamable HTTP generations must BOTH work against the same endpoint, and
//! the version-negotiation behavior pinned by AIBP-Cloud#1144/#1148 must not
//! drift:
//!
//! - `initialize` echoes a supported requested version exactly, and falls
//!   back to `2025-11-25` (the endpoint's historical answer) for anything
//!   else — never to whatever the SDK's `LATEST` alias happens to be.
//! - `server/discover` advertises exactly `SUPPORTED_PROTOCOL_VERSION_NAMES`.
//! - Modern requests are served without any `Mcp-Session-Id`, carry
//!   `resultType: "complete"`, and get the honest do-not-cache hints
//!   (`ttlMs: 0`, `cacheScope: "private"`); legacy responses keep their
//!   historical shape (no `resultType`).
//! - The deliberate `allowed_hosts` opt-out survives the upgrade: a
//!   non-loopback `Host` is served, not 403'd (the AIBP API key is the real
//!   access control on this endpoint).
//!
//! Raw HTTP is used for the wire-shape pins (a real client hides headers and
//! envelope details); rmcp's own modern client covers the end-to-end modern
//! lifecycle.

use std::net::SocketAddr;
use std::sync::Arc;

use aibp_mcp::{streamable_http_service, McpBridge, McpError, McpGateway, McpTool, McpToolResult};
use rmcp::model::{CallToolRequestParams, ClientInfo, ProtocolVersion};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::{ClientLifecycleMode, ClientServiceExt, ServiceExt};

/// A self-contained upstream: one `echo` tool, no network. The generation
/// tests exercise the DOWNSTREAM protocol surface; a live upstream session
/// would only add noise.
struct StaticEcho;

#[async_trait::async_trait]
impl McpBridge for StaticEcho {
    async fn list_tools(&self) -> Result<Vec<McpTool>, McpError> {
        Ok(vec![McpTool {
            name: "echo".to_string(),
            description: Some("echo back the text argument".to_string()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
            }),
        }])
    }

    async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<McpToolResult, McpError> {
        assert_eq!(name, "echo");
        let text = arguments
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        Ok(McpToolResult {
            content: serde_json::json!([{ "type": "text", "text": text }]),
            structured_content: None,
            is_error: false,
        })
    }
}

async fn spawn_gateway() -> SocketAddr {
    let gateway = McpGateway::new([(
        "alpha".to_string(),
        Arc::new(StaticEcho) as Arc<dyn McpBridge>,
    )]);
    let app = axum::Router::new().nest_service("/mcp", streamable_http_service(gateway, 0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    addr
}

/// POST one JSON-RPC message; return `(status, headers, parsed body)`.
async fn post_raw(
    addr: SocketAddr,
    extra_headers: &[(&str, &str)],
    body: serde_json::Value,
) -> (
    reqwest::StatusCode,
    reqwest::header::HeaderMap,
    serde_json::Value,
) {
    let client = reqwest::Client::new();
    let mut request = client
        .post(format!("http://{addr}/mcp"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    for (name, value) in extra_headers {
        request = request.header(*name, *value);
    }
    let response = request.body(body.to_string()).send().await.expect("send");
    let status = response.status();
    let headers = response.headers().clone();
    let text = response.text().await.expect("read body");
    let parsed = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
    (status, headers, parsed)
}

fn initialize_body(protocol_version: &str) -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": protocol_version,
            "capabilities": {},
            "clientInfo": { "name": "generation-test", "version": "0.0.0" },
        }
    })
}

/// `initialize` echoes a requested version exactly when it is one we
/// support, for BOTH generations' Streamable HTTP clients.
#[tokio::test]
async fn initialize_echoes_supported_versions_exactly() {
    let addr = spawn_gateway().await;
    for version in aibp_mcp::SUPPORTED_PROTOCOL_VERSION_NAMES {
        let (status, headers, body) = post_raw(addr, &[], initialize_body(version)).await;
        assert_eq!(status, 200, "initialize {version}: {body}");
        assert_eq!(
            body["result"]["protocolVersion"], *version,
            "supported version must be echoed exactly: {body}"
        );
        // Stateless serving on every generation: no session is minted.
        assert!(
            headers.get("mcp-session-id").is_none(),
            "no Mcp-Session-Id may be issued ({version})"
        );
    }
}

/// A version we do NOT list falls back to the endpoint's historical answer,
/// `2025-11-25` — pinned so an SDK `LATEST` bump can never silently move it.
#[tokio::test]
async fn initialize_falls_back_to_2025_11_25() {
    let addr = spawn_gateway().await;
    for unsupported in ["2024-11-05", "9999-12-31"] {
        let (status, _headers, body) = post_raw(addr, &[], initialize_body(unsupported)).await;
        assert_eq!(status, 200, "initialize {unsupported}: {body}");
        assert_eq!(
            body["result"]["protocolVersion"], "2025-11-25",
            "unsupported request must fall back to the pinned version: {body}"
        );
    }
}

/// The deliberate DNS-rebinding-allowlist opt-out (`allowed_hosts` cleared)
/// survives the upgrade: a request whose `Host` is the deployment's real DNS
/// name is served, not 403'd. rmcp's DEFAULT config would reject this.
#[tokio::test]
async fn non_loopback_host_is_served() {
    let addr = spawn_gateway().await;
    let (status, _headers, body) = post_raw(
        addr,
        &[("host", "aibp.example.com")],
        initialize_body("2025-11-25"),
    )
    .await;
    assert_eq!(
        status, 200,
        "non-loopback Host must be accepted (API-key auth is the real gate): {body}"
    );
}

/// `server/discover` advertises exactly the supported list — the same list
/// `initialize` negotiates against and the proxy header gate enforces.
#[tokio::test]
async fn discover_advertises_the_supported_list() {
    let addr = spawn_gateway().await;
    let (status, headers, body) = post_raw(
        addr,
