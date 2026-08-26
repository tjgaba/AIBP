//! The per-server `protocol_version` bridge contract (AIBP-Cloud#1151):
//!
//! - `protocol_version: "2026-07-28"` opens the upstream session with the
//!   handshake-free `server/discover` lifecycle — the only way to reach a
//!   server that no longer answers `initialize`.
//! - The selection is EXPLICIT in both directions: a modern-only server
//!   under the default (legacy handshake) config fails visibly, and a
//!   legacy server under the `2026-07-28` config fails visibly. No probe,
//!   no silent cross-generation fallback — automatic bridging is how
//!   version/session context ends up crossing the protocol boundary (the
//!   open bug class in auto-bridging gateways).
//! - Downstream context never crosses to the upstream: the bridge opens
//!   its own session, so the caller's `Authorization`, session id, and
//!   protocol version header are absent from upstream requests by
//!   construction — pinned here against a header-capturing upstream.
//! - A stateful legacy upstream receives the COMPLETE handshake sequence
//!   (`initialize` → `notifications/initialized` → operation) on every
//!   bridge session.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aibp_mcp::{
    streamable_http_service, EphemeralBridge, McpBridge, McpGateway, McpProtocol, McpUpstream,
    RmcpBridge,
};
use axum::extract::State;
use axum::response::IntoResponse;

/// Which generation the stub upstream speaks.
#[derive(Clone, Copy, PartialEq)]
enum StubGeneration {
    /// Answers `initialize` (optionally minting a session id); rejects
    /// `server/discover` with JSON-RPC method-not-found.
    Legacy { stateful: bool },
    /// Answers `server/discover` and stateless operations; rejects
    /// `initialize` with JSON-RPC method-not-found.
    ModernOnly,
}

#[derive(Default)]
struct StubRecorder {
    initialize: AtomicUsize,
    discover: AtomicUsize,
    /// JSON-RPC method sequence, in arrival order.
    sequence: Mutex<Vec<String>>,
    /// Headers seen on the most recent `tools/call`.
    call_headers: Mutex<Vec<(String, String)>>,
}

#[derive(Clone)]
struct Stub {
    generation: StubGeneration,
    recorder: Arc<StubRecorder>,
}

async fn stub_mcp(
    State(stub): State<Stub>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let message: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return (axum::http::StatusCode::BAD_REQUEST, "not json").into_response(),
    };
    let method = message["method"].as_str().unwrap_or_default().to_string();
    let id = message["id"].clone();
    // A STATEFUL legacy server enforces its session: every post-initialize
    // request must carry the exact minted id, or the sequence test would
    // pass even if the bridge dropped the session header entirely.
    if let StubGeneration::Legacy { stateful: true } = stub.generation {
        if method != "initialize" {
            let session = headers.get("mcp-session-id").and_then(|v| v.to_str().ok());
            if session != Some("sess-legacy-1") {
                return (
                    axum::http::StatusCode::NOT_FOUND,
                    format!("missing or wrong session id on {method}: {session:?}"),
                )
                    .into_response();
            }
        }
    }
    stub.recorder
        .sequence
        .lock()
        .expect("sequence lock")
        .push(method.clone());
    let respond = |result: serde_json::Value| {
        (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            serde_json::json!({ "jsonrpc": "2.0", "id": id.clone(), "result": result }).to_string(),
        )
            .into_response()
    };
    let method_not_found = |what: &str| {
        (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": id.clone(),
                "error": { "code": -32601, "message": format!("method not found: {what}") }
            })
            .to_string(),
        )
            .into_response()
    };
    match method.as_str() {
        "initialize" => {
            stub.recorder.initialize.fetch_add(1, Ordering::SeqCst);
            match stub.generation {
                StubGeneration::ModernOnly => method_not_found("initialize"),
                StubGeneration::Legacy { stateful } => {
                    let result = serde_json::json!({
                        "protocolVersion": "2025-11-25",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "stub", "version": "0.0.0" },
                    });
                    if stateful {
                        (
                            [
                                (axum::http::header::CONTENT_TYPE, "application/json"),
                                (
                                    axum::http::HeaderName::from_static("mcp-session-id"),
