//! End-to-end test of the **scoped** gateway (`/mcp/{server}`): AIBP as an
//! MCP server fronting exactly one registered upstream, serving its tools
//! under their original (un-namespaced) names.
//!
//! Topology, all real Streamable HTTP over ephemeral ports (no mock
//! transport):
//!
//!   downstream rmcp client  ──►  McpGateway (scoped "alpha")  ──►  upstream "alpha" (echo)
//!
//! Pins: `initialize` reports the scoped server's name; `tools/list` strips
//! the `alpha__` prefix; `tools/call` accepts both the bare and the
//! namespaced spelling; a foreign prefix stays pinned to the scoped upstream;
//! ACL patterns keep their namespaced meaning; unknown/disabled servers
//! resolve to no gateway at all.

use std::net::SocketAddr;
use std::sync::Arc;

use aibp_core::{AibpSnapshot, McpServer, ResourceEntry};
use aibp_mcp::{streamable_http_service, McpGateway, ToolAcl};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorData,
    ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerInfo, Tool,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::{RoleServer, ServerHandler, ServiceExt};

/// A real upstream MCP server exposing one echo tool under `tool_name`,
/// prefixing its reply with `label` so routing is observable.
#[derive(Clone)]
struct LabeledEcho {
    label: &'static str,
    tool_name: &'static str,
}

impl ServerHandler for LabeledEcho {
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
        let tool = Tool::new(
            self.tool_name,
            "Echo back the provided text",
            schema.as_object().expect("schema is an object").clone(),
        );
        Ok(ListToolsResult::with_all_items(vec![tool]))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        if request.name != self.tool_name {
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
        Ok(
            CallToolResult::success(vec![ContentBlock::text(format!("{}:{text}", self.label))])
                .into(),
        )
    }

    fn get_info(&self) -> ServerInfo {
        let mut info = ServerInfo::default();
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info
    }
}

/// Start a labeled upstream echo server; return its bound address.
async fn spawn_upstream(label: &'static str, tool_name: &'static str) -> SocketAddr {
    let service = StreamableHttpService::new(
        move || Ok(LabeledEcho { label, tool_name }),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
