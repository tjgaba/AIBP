//! Serve the MCP gateway on a local port so the OFFICIAL MCP conformance
//! suite can be run against the exact `/mcp/{server}` protocol surface the
//! data plane ships (AIBP-Cloud#1144 acceptance):
//!
//! ```text
//! cargo run -p aibp-mcp --example conformance_server
//! # optional: bind a different address (default 127.0.0.1:3111)
//! cargo run -p aibp-mcp --example conformance_server -- 127.0.0.1:4000
//! npx -y @modelcontextprotocol/conformance server --url http://127.0.0.1:3111/mcp
//! ```
//!
//! The chain is the production one end to end: the conformance client talks
//! to a SCOPED [`McpGateway`] (original tool names, as `/mcp/{server}`
//! serves them), which reaches an in-process upstream MCP server through the
//! real `EphemeralBridge` — connect, list, call, disconnect per operation.
//! The upstream implements the tool set the suite's `tools-call-*` scenarios
//! prescribe (`test_simple_text`, `test_image_content`, …), each returning
//! the exact content the scenario checks.
//!
//! Expected NON-passes, all deliberate surface decisions rather than bugs:
//! prompts/resources/completions scenarios (tools-only gateway),
//! sampling / elicitation / progress / logging scenarios (server-initiated
//! frames a cross-upstream aggregator does not relay; `logging/setLevel` is
//! also deleted by the 2026-07-28 revision), and the `Host`-allowlist half
//! of `dns-rebinding-protection` (deliberately disabled — the endpoint is
//! server-to-server and API-key-gated in production; see
//! `streamable_http_service`).
//!
//! Auth, quota, and guardrails live in the proxy layer above this service
//! and are deliberately absent here — the suite probes the protocol, not
//! AIBP governance.

use std::sync::Arc;

use aibp_mcp::{streamable_http_service, McpGateway};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorData,
    ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerInfo, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{RoleServer, ServerHandler};

/// 1x1 red-pixel PNG.
const TEST_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
/// Minimal (headers-only) WAV.
const TEST_WAV_BASE64: &str = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";

/// The upstream: implements the conformance suite's prescribed test tools.
#[derive(Clone, Default)]
struct ConformanceUpstream;

fn tool(name: &str, description: &str) -> Tool {
    let schema = serde_json::json!({ "type": "object", "properties": {} });
    let schema_obj = schema.as_object().expect("schema is an object").clone();
    Tool::new(name.to_string(), description.to_string(), schema_obj)
}

/// The `(content, is_error)` each conformance tool must answer with.
fn conformance_result(name: &str) -> Option<(serde_json::Value, bool)> {
    match name {
        "test_simple_text" => Some((
            serde_json::json!([
                { "type": "text", "text": "This is a simple text response for testing." }
            ]),
            false,
        )),
        "test_image_content" => Some((
            serde_json::json!([
                { "type": "image", "data": TEST_PNG_BASE64, "mimeType": "image/png" }
            ]),
            false,
        )),
        "test_audio_content" => Some((
            serde_json::json!([
                { "type": "audio", "data": TEST_WAV_BASE64, "mimeType": "audio/wav" }
            ]),
            false,
        )),
        "test_embedded_resource" => Some((
