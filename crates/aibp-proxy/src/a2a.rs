//! `/a2a/:agent` — the downstream-facing A2A gateway endpoint.
//!
//! AIBP fronts each registered A2A agent: a caller reaches an agent through
//! `/a2a/<agent>`, and its card is served (with the service URL rewritten to
//! point back at the gateway) at `/a2a/<agent>/.well-known/agent-card.json`.
//! The caller authenticates with an AIBP API key — the [`AuthenticatedKey`]
//! extractor rejects a missing or invalid key with `401` before the request
//! reaches the agent. The endpoint is rebuilt from the current configuration
//! snapshot on each request, so it always reflects the live `a2a_agents` set.
//!
//! A `message/send` (and every other JSON-RPC call) is governed by the SAME
//! pipeline as an LLM request, keyed on the caller's API key: per-agent access
//! control (the key's `allowed_agents`), rate-limit + budget (`quota::enforce`),
//! and a usage event into the shared sink. The upstream credential is held
//! gateway-side and never reaches the caller. Guardrails over A2A message
//! content run on the INPUT hook: the caller's message text is screened
//! before the agent is contacted, on the same env / api-key / team scopes
//! an LLM request resolves. `/a2a` carries no model or MCP-server id, so a
//! guardrail attached to one of those scopes does not apply here (the
//! attachment schema says as much) — an env-wide DLP rule does. The OUTPUT
//! hook is not wired: an A2A answer arrives as artifacts and status updates
//! across a stream that may run for hours, and moderating it needs the
//! streamed-output machinery the LLM surfaces have, not a one-shot check.
//!
//! The request body is forwarded verbatim to the upstream agent, so the caller
//! speaks whichever A2A wire version the agent is pinned to; the gateway does
//! not translate between the 0.3 and 1.0 formats here.
//!
//! `message/stream` and `tasks/resubscribe` are relayed as a live SSE stream —
//! each event reaches the caller as the agent pushes it, which is the whole
//! point of those methods: an A2A task runs for minutes or hours and reports
//! progress as it goes. Those calls carry no upstream deadline for the same
//! reason (the unary `timeout_ms` would cut every long task off), so downstream
//! liveness rests on the SSE keep-alive. Their usage event and quota
//! reservation are tied to the stream's real lifetime via a drop guard, so a
//! caller that walks away mid-task is still accounted for.

use std::time::{Duration, Instant};

use aibp_a2a::{
    canonical_operation, is_stream_end, is_streaming_operation, request_text,
    upstream_from_a2a_agent, A2aBridge, A2aCallFacts, A2aError, HttpBridge, ResultText,
};
use aibp_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::body::to_bytes;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;

use crate::auth::AuthenticatedKey;
use crate::reject::AibpPath;
use crate::request_id::new_request_id;
use crate::state::ProxyState;

/// Bounded `model` metric label for /a2a requests — A2A has no resolved model,
/// and the agent name is a path segment (bounded by the registered set, but
/// kept as a fixed label to match the /mcp convention and #451).
const A2A_MODEL_LABEL: &str = "a2a";

/// One A2A call's protocol-level identity, read off its JSON-RPC envelopes and
/// carried to the usage emit.
///
/// [`A2aCallFacts`] keeps accumulating as responses (or stream events) arrive,
/// so the emit records the task the call ended on rather than the one it
/// started with.
struct A2aCall {
    /// The wire method exactly as the caller wrote it — unbounded, kept for
    /// forensics.
    method: String,
    /// The bounded operation that method names, for aggregation.
    operation: &'static str,
    /// The wire version the agent is pinned to (`0.3` / `1.0`).
    protocol_version: &'static str,
    facts: A2aCallFacts,
    /// How the stream behaved, for a streaming call. Left at its default for
    /// a unary one, which observes none of the stream series.
    stream: A2aStreamProgress,
    /// What was said, for token metering and opt-in content capture.
    text: A2aCallText,
    /// Guardrails that governed this call, plus the decisions they recorded.
    /// Kept on the call because a streamed emit may happen from `Drop`, long
    /// after the handler frame that resolved the chain has returned.
    applied_guardrails: Vec<aibp_core::AppliedGuardrail>,
    guardrail_monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    guardrail_audit: crate::usage_attr::GuardrailAudit,
    /// `UsageEvent::request_headers`, captured off the inbound request.
    request_headers: std::collections::BTreeMap<String, String>,
    /// When the gateway received the request — the origin of the
    /// caller-side time to first event.
    request_started: Instant,
    /// The normalised inbound client, for the by-client token series.
    client_type: String,
}

/// The words exchanged on one A2A call.
///
/// An agent reports no token usage — there is no `usage` block in the
/// protocol — so the only way a call can be metered at all is to count what
/// passed through. Both buffers are bounded by
/// [`crate::token_estimate::push_capped`]: a request body has no size limit by
/// default and an A2A task may stream for hours, and both are retained for the
/// life of the call. Past the bound the text becomes a prefix and the estimate
/// a lower bound, rather than the buffer growing without limit.
struct A2aCallText {
    /// The caller's message text.
    request: String,
    /// The agent's, under the protocol's own per-artifact append/replace rule.
    response: ResultText,
}

/// What a streamed A2A call did on the wire, accumulated as events pass.
///
/// A stream is the only place these can be observed: once the response head is
/// out, nothing downstream of it can say how long the first event took, how
/// many followed, or whether the caller was still there at the end.
#[derive(Default)]
struct A2aStreamProgress {
    /// Time from the call starting to the upstream's first event. `None` until
    /// one arrives — a stream that opens and produces nothing never sets it,
    /// and no figure is invented for it.
    ttfb: Option<Duration>,
    /// Time from the gateway receiving the request to that first event being
    /// handed to the caller.
    downstream_ttfb: Option<Duration>,
    /// Events relayed downstream.
    event_count: u32,
    /// Set when the upstream stream ends — exhausted or faulted. Still false
    /// when the guard drops means the generator was cancelled underneath us,
    /// which is a caller that hung up mid-task.
    reached_end: bool,
}

/// Whether an operation's words are the agent GENERATING something, and so
/// worth metering and capturing.
///
/// `message/send` and `message/stream` are the two that make an agent produce.
/// Everything else reads back a task the gateway has already accounted for:
/// `tasks/get` returns the whole task on every poll and `tasks/resubscribe`
/// replays its stream from the start, so counting those would report one
/// answer as many times as a client cared to look at it.
fn meters_content(operation: &str) -> bool {
    matches!(operation, "message/send" | "message/stream")
}

/// Serve a JSON-RPC request to `/a2a/:agent`. Authentication (`401`), per-agent
/// ACL (`403`), and rate-limit + budget (`429` / budget error) gate the call
/// before the request is forwarded to the upstream agent; a usage event is
/// emitted either way.
pub async fn a2a_endpoint(
    auth: AuthenticatedKey,
    AibpPath(agent): AibpPath<String>,
    State(state): State<ProxyState>,
    request: Request,
) -> Response {
    let started = Instant::now();
    let request_id = request
        .extensions()
        .get::<crate::request_id::RequestId>()
        .map(|r| r.0.clone())
        .unwrap_or_else(new_request_id);
    // The request's trace bundle (AIBP-Cloud#1279), minted beside the id.
    let trace = request
        .extensions()
        .get::<std::sync::Arc<aibp_obs::RequestTraceBundle>>()
        .cloned();
    let api_key_id = auth.entry.id.clone();
    let http_method = request.method().clone();
    // `dispatch` takes the key by value; the terminal emit below still needs
    // the caller's team / user labels (the handle is an `Arc` clone).
    let caller_auth = auth.clone();

    let response = dispatch(auth, &agent, &state, request, &request_id, trace, started).await;

    let elapsed = started.elapsed();
    let status = response.status().as_u16();
    let streamed = crate::attribution::stream_owns_access_log();
    let a2a_upstream = crate::request_metrics::Upstream {
        provider: "a2a",
        model: A2A_MODEL_LABEL,
        stream: streamed,
        ..Default::default()
    };
    if streamed {
        // A streamed call ends when the agent's last event is relayed or
        // the caller walks away, both of which are below this frame and
        // minutes away. Park the line; `StreamUsageOnDrop` writes it beside
        // the usage event that already reports that ending
        // (AIBP-Cloud#1571).
        crate::attribution::defer_access_log(
            crate::attribution::PendingAccessLog::new(
                http_method.as_str(),
                "/a2a",
                &request_id,
                &api_key_id,
                started,
            )
            .with_model("a2a", ""),
            crate::request_metrics::PendingRequestMetrics::at_stream_end(
                &state,
                "/a2a",
                crate::request_metrics::Caller::new(&caller_auth),
                a2a_upstream,
                started,
            ),
        );
    } else {
        let target = crate::attribution::AccessLogTarget::current();
        crate::attribution::emit_access_log(AccessLog {
            method: http_method.as_str(),
            path: "/a2a",
            status,
            latency: elapsed,
            duration: elapsed,
            provider: Some("a2a"),
            model: None,
            upstream_model: target.upstream_model(),
            provider_key_id: target.provider_key_id(),
            api_key_id: Some(&api_key_id),
            // Counted inside `dispatch`, which hands back only a rendered
            // `Response`; filled from the request's terminal usage event
            // (`attribution::note_terminal_event`).
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            request_id: &request_id,
            // Same as `/mcp`: `dispatch` returns an already-rendered
            // `Response`, so no typed error reaches this point; the
            // request's terminal usage event names the failure on this line
            // when it is completed (`attribution::note_terminal_event`).
            error_kind: None,
            error: None,
            provider_request_id: None,
            served_by_model: None,
            routing_attempt_count: None,
            routing_fallback_count: None,
            mcp: None,
            cache: None,
            request_body_bytes: None,
            response_body_bytes: None,
        });
        crate::request_metrics::record(
            &state,
            "/a2a",
            crate::request_metrics::Caller::new(&caller_auth),
            a2a_upstream,
            status,
            elapsed,
        );
    }
    response
}

async fn dispatch(
    auth: AuthenticatedKey,
    agent: &str,
    state: &ProxyState,
    request: Request,
    request_id: &str,
    trace: Option<std::sync::Arc<aibp_obs::RequestTraceBundle>>,
    request_started: Instant,
) -> Response {
    // Resolve the agent from the live snapshot. A disabled agent is treated as
    // absent — not served, same as a missing one.
    let snapshot = state.snapshot.load();
    let entry = match snapshot.a2a_agents.get_by_name(agent) {
        Some(entry) if entry.value.enabled => entry,
        _ => return (StatusCode::NOT_FOUND, format!("unknown A2A agent: {agent}")).into_response(),
    };

    // Per-agent access control, keyed on the same API key object as LLM/MCP
    // access. A key with no `allowed_agents` reaches none (grant is explicit).
    if !auth.key().can_access_agent(agent) {
        return (
            StatusCode::FORBIDDEN,
            format!("this key may not reach A2A agent: {agent}"),
        )
            .into_response();
    }

    let upstream = upstream_from_a2a_agent(&entry.value);

    let (parts, body) = request.into_parts();
    let request_headers =
        crate::client_ip::capture_request_headers(&parts.headers, &state.snapshot.load());
    crate::attribution::note_request_headers(&request_headers);
    // Resolved here rather than inside the bridge: the inbound headers exist
    // only on this side, and the same resolved set serves the buffered and the
    // streaming dispatch below.
    let forwarded = aibp_a2a::forwarded_client_headers(&entry.value, Some(&parts.headers));
    let bytes = match to_bytes(
        body,
        crate::error::body_read_cap(state.request_body_limit_bytes),
    )
    .await
    {
        Ok(bytes) => bytes,
        // Cap hit → 413 in the standard envelope, matching the
        // Content-Length middleware's answer on this route.
        Err(err) if crate::error::is_length_limit_error(&err) => {
            return crate::error::ProxyError::RequestTooLarge {
                limit_bytes: state.request_body_limit_bytes,
            }
            .into_response();
        }
        Err(_) => return (StatusCode::BAD_REQUEST, "invalid request body").into_response(),
    };
    let value: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => return (StatusCode::BAD_REQUEST, "invalid JSON-RPC body").into_response(),
    };
    let method = value
        .get("method")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let rpc_id = value.get("id").cloned();
    let operation = canonical_operation(&method);
    // To the request's attribution cell, so a caller that hangs up while the
    // agent is still thinking files a row naming the agent and the call
    // rather than an anonymous 499 (AIBP-Cloud#1571). Both spellings: the
    // raw method, and the canonical operation a per-operation figure groups
    // by — the completed row carries both, so this one must too.
    crate::attribution::note_a2a_call(agent, &method, operation);
    let mut call = A2aCall {
        operation,
        method,
        protocol_version: upstream.protocol_version.as_wire_str(),
        facts: A2aCallFacts::default(),
        stream: A2aStreamProgress::default(),
        text: A2aCallText {
            // Only the operations that make an agent GENERATE are metered.
            // A read (`tasks/get`, `tasks/resubscribe`) hands back the same
            // answer on every poll, and counting those would let a client
            // polling a ten-minute task report its answer six hundred times —
            // swamping exactly the per-agent figures this exists to produce.
            request: if meters_content(operation) {
                request_text(&value, crate::token_estimate::push_capped)
            } else {
                String::new()
            },
            response: ResultText::default(),
        },
        applied_guardrails: Vec::new(),
        guardrail_monitor_hits: Vec::new(),
        guardrail_audit: None,
        request_headers,
        request_started,
        client_type: state
            .client_classifier
            .classify(
                parts
                    .headers
                    .get(axum::http::header::USER_AGENT)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default(),
            )
            .to_string(),
    };
    // Read before the upstream is contacted, so a call that never lands still
    // records which task the caller was asking about.
    call.facts.observe_request(&value);

    // Input guardrails. Before the reservation, like every other surface
    // (#542): a content-policy refusal must not burn an RPM slot. This
    // endpoint used to run no chain at all, so an operator's env-wide
    // policy was a no-op the moment a caller switched from `/v1/*` to
    // `/a2a/*` with the same key.
    let guardrail_chain = state
        .guardrail_index
        .resolve(&aibp_guardrails::RequestContext {
            passthrough_route_id: "",
            model_id: "",
            mcp_server_id: "",
            api_key_id: &auth.entry.id,
            team_id: auth.key().team_id.as_deref(),
        });
    call.applied_guardrails = guardrail_chain.applied().to_vec();
    call.guardrail_audit = guardrail_chain.audit_log();
    if let Some(response) = guardrail_block_response(
        state,
        &snapshot,
        &auth,
        request_id,
        agent,
        &guardrail_chain,
        &mut call,
        &value,
        rpc_id.clone(),
        trace.as_ref(),
    )
    .await
    {
        return response;
    }

    // Reuse the LLM path's rate-limit + budget gate. The reservation is held
    // for the call and released without committing tokens: the counts this
    // endpoint reports are the gateway's own reading of the words, not an
    // agent's billed usage, so they are REPORTED but never CHARGED. Token
    // windows and token budgets therefore do not move on A2A traffic, which
    // is deliberate — inferring a spend limit from an estimate would throttle
    // callers on a number no provider ever confirmed. On 429 /
    // budget-exceeded this returns before the upstream is contacted.
    let reservation = match crate::quota::enforce(state, &snapshot, &auth, None).await {
        Ok(reservation) => reservation,
        Err(err) => {
            emit_a2a_usage(
                state,
                &snapshot,
                &auth,
                request_id,
                agent,
                &call,
                err.status().as_u16(),
                Duration::ZERO,
                trace.as_ref(),
                /* dispatched */ false,
                Some(&err),
            );
            let response = err.into_response();
            return response;
        }
    };

    if is_streaming_operation(call.operation) {
        return dispatch_stream(
            auth,
            agent,
            state,
            &snapshot,
            request_id,
            trace.clone(),
            upstream,
            forwarded,
            value,
            call,
            rpc_id,
            reservation,
        )
        .await;
    }
    let _reservation = reservation;

    let bridge = HttpBridge::new(upstream).with_forwarded_client_headers(forwarded);
    let started = Instant::now();
    crate::attribution::note_upstream_wait_begin();
    let result = bridge.send(&value).await;
    crate::attribution::note_upstream_wait_end(result.is_ok());
    let latency = started.elapsed();

    match result {
        Ok(response_value) => {
            call.facts.observe_result(&response_value);
            if meters_content(call.operation) {
                call.text
                    .response
                    .observe(&response_value, crate::token_estimate::push_capped);
            }
            emit_a2a_usage(
                state,
                &snapshot,
                &auth,
