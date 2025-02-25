//! Regression tests for the two rmcp 3.x client-side defaults that would
//! silently change the gateway's cost and isolation posture if left at their
//! SDK values (AIBP-Cloud#1144):
//!
//! 1. **MRTR auto-retry.** `RunningService::call_tool` drives SEP-2322
//!    multi-round-trip requests automatically — up to 10 upstream round
//!    trips for ONE inbound call. The bridge must send exactly one request
//!    per inbound `tools/call` and surface a non-final (`input_required`)
//!    answer as a clean error, never a hidden retry loop.
//! 2. **Client response cache.** rmcp enables a per-peer response cache by
//!    default, honoring the server's `ttlMs` hint. The bridge is shared
//!    across every AIBP caller reaching the same upstream, so a cached
//!    response would cross tenant boundaries. The bridge must disable it:
//!    two identical requests on ONE session must both reach the upstream,
//!    even when the upstream advertises a large `ttlMs`.
//!
//! The upstream here is a raw axum JSON-RPC stub, not an rmcp server: the
//! tests need full control of the wire (an `input_required` result, a large
//! `ttlMs`) and an exact request counter.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use aibp_mcp::{McpBridge, McpUpstream, RmcpBridge};
use axum::extract::State;
use axum::response::IntoResponse;

/// Counts upstream `tools/list` and `tools/call` requests, so the tests can
/// assert exactly how many times the bridge actually hit the wire.
#[derive(Default)]
struct StubCounters {
    list: AtomicUsize,
    call: AtomicUsize,
}

/// Behavior switch for the stub's `tools/call` answer.
#[derive(Clone, Copy)]
enum CallBehavior {
    /// Answer with a SEP-2322 `input_required` result (non-final).
    InputRequired,
    /// Answer with a SEP-2663 `task` result (asynchronous execution).
    Task,
    /// Answer `404 Not Found` — the Streamable HTTP signal for an expired
    /// session (the stub also mints a session id on `initialize` so the
    /// bridge's requests are session-bearing).
    ExpiredSession,
}

#[derive(Clone)]
struct Stub {
    counters: Arc<StubCounters>,
    call_behavior: Option<CallBehavior>,
}

/// Minimal legacy Streamable HTTP endpoint: answers `initialize`, accepts
/// `notifications/initialized`, serves `tools/list` / `tools/call`.
async fn stub_mcp(State(stub): State<Stub>, body: axum::body::Bytes) -> axum::response::Response {
    let message: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return (axum::http::StatusCode::BAD_REQUEST, "not json").into_response(),
    };
    let method = message["method"].as_str().unwrap_or_default();
    let id = message["id"].clone();
    let respond = |result: serde_json::Value| {
        (
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string(),
        )
            .into_response()
    };
    match method {
        "initialize" => {
            let result = serde_json::json!({
                "protocolVersion": "2025-11-25",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "stub", "version": "0.0.0" },
            });
            // The expired-session scenario needs session-BEARING requests,
            // so its handshake mints a session id like a stateful server.
            if matches!(stub.call_behavior, Some(CallBehavior::ExpiredSession)) {
                return (
                    [
                        (axum::http::header::CONTENT_TYPE, "application/json"),
                        (
                            axum::http::HeaderName::from_static("mcp-session-id"),
                            "sess-1",
                        ),
                    ],
                    serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string(),
                )
                    .into_response();
            }
            respond(result)
        }
        "notifications/initialized" => axum::http::StatusCode::ACCEPTED.into_response(),
