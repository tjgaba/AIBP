//! `/mcp` and `/mcp/{server}` — the downstream-facing MCP gateway endpoints.
//!
//! AIBP presents as a single MCP server to a downstream agent: it aggregates
//! the tools of the registered `mcp_servers` and routes tool calls back to
//! them. `/mcp/{server}` scopes the same gateway to one registered server,
//! serving its tools under their original (un-namespaced) names. The caller authenticates with an AIBP API key — the
//! [`AuthenticatedKey`] extractor rejects a missing or invalid key with `401`
//! before the request reaches the gateway. The gateway is rebuilt from the
//! current configuration snapshot on each request, so it always reflects the
//! live `mcp_servers` set.
//!
//! A `tools/call` is governed by the SAME pipeline as an LLM request, keyed on
//! the caller's API key: per-tool access control (the layered MCP ACL),
//! rate-limit + budget (`quota::enforce_mcp`, which adds the key's per-MCP-server
//! limit to the shared layers), guardrails on both the tool arguments (input)
//! and the tool result (output), and a usage event into the shared sink.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use aibp_core::models::McpServerAllowlist;
use aibp_obs::{AccessLog, McpAccessLog, UsageEvent};
use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use tower::ServiceExt;

use crate::auth::AuthenticatedKey;
use crate::request_id::new_request_id;
use crate::state::ProxyState;

/// Bounded `model` metric label for /mcp requests — MCP has no resolved
/// model, and the tool name is caller-controlled (unbounded Prometheus
/// cardinality, same rule as passthrough's #451 sentinel).
const MCP_MODEL_LABEL: &str = "mcp";

/// What this request turned out to be, filled in by `dispatch` as it learns
/// it and read by the access log `serve` writes (#1181). Owned rather than
/// borrowed because the body it is parsed from is consumed on the way to the
/// gateway.
#[derive(Default)]
struct McpRequestLog {
    /// JSON-RPC `method`, absent when the body is not a single JSON-RPC
    /// message (a batch, or unparsable) — never invented. Truncated like
    /// `tool`: an unknown method is caller-controlled text.
    method: Option<String>,
    /// `tools/call` only: the tool name as the caller spelled it, which is
    /// the namespaced `<server>__<tool>` form on `/mcp`, truncated to
    /// [`MAX_LOGGED_TOOL_BYTES`].
    tool: Option<String>,
    /// `tools/list` only: the upstream and post-ACL tool counts.
    tools: Option<aibp_mcp::ToolsListCounts>,
}

/// Cap for the caller-controlled strings on the access line — the same bound
/// the telemetry sinks apply to the tool name, on a UTF-8 boundary.
const MAX_LOGGED_TOOL_BYTES: usize = 256;

fn truncate_for_log(value: &str) -> String {
    let mut end = MAX_LOGGED_TOOL_BYTES.min(value.len());
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_string()
}

impl McpRequestLog {
    fn fields(&self) -> McpAccessLog<'_> {
        McpAccessLog {
            method: self.method.as_deref(),
            tool: self.tool.as_deref(),
            tools_total: self.tools.map(|c| c.total),
            tools_returned: self.tools.map(|c| c.returned),
        }
    }
}

/// Just enough of a JSON-RPC request to tell a tool call apart from the MCP
/// handshake / discovery methods, recover the called tool's name + arguments,
/// and echo the request id back in a synthesized error. Unknown fields ignored.
#[derive(Deserialize)]
struct JsonRpcPeek {
    method: Option<String>,
    params: Option<PeekParams>,
    /// JSON-RPC request id, echoed back if the gateway synthesizes an error.
    id: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct PeekParams {
    /// The namespaced `<server>__<tool>` name on a `tools/call`.
    name: Option<String>,
    /// The tool arguments, scanned by input guardrails.
    arguments: Option<serde_json::Value>,
}

/// Serve a `/mcp` request. The [`AuthenticatedKey`] extractor enforces a valid
/// AIBP API key (responding `401` otherwise). A `tools/call` is then subject to
/// the same rate-limit and budget governance as an LLM request — keyed on the
/// caller's API key — before being handled by an MCP gateway built from the
/// current snapshot's `mcp_servers`, and a usage event is emitted into the same
/// pipeline as LLM calls. The `initialize` / `tools/list` handshake and discovery
/// methods pass through ungated and unmetered.
pub async fn mcp_endpoint(State(state): State<ProxyState>, request: Request) -> Response {
    serve(state, request, None).await
}

/// Serve a `/mcp/{server}` request: the single-server variant of
/// [`mcp_endpoint`]. The path names a registered MCP server; the gateway is
/// scoped to it and serves its tools under their original names (`tools/call`
/// also accepts the namespaced form). Everything else — auth, per-tool ACL,
/// quota, guardrails, usage — is the same pipeline as the aggregated endpoint;
/// only the server selection and the tool-name surface differ. An unknown or
/// disabled server is `404` (after auth, so an unauthenticated caller learns
/// nothing about which servers exist).
pub async fn mcp_scoped_endpoint(
    crate::reject::AibpPath(server): crate::reject::AibpPath<String>,
    State(state): State<ProxyState>,
    request: Request,
) -> Response {
    serve(state, request, Some(server)).await
}

/// The resolved caller of a `/mcp` request.
struct McpCaller {
    auth: AuthenticatedKey,
    /// The anonymous entry's server allowlist, which caps what this
    /// caller may see and call. `None` when the caller authenticated —
    /// an authenticated principal is bounded by its own grant alone.
    anonymous_allowlist: Option<McpServerAllowlist>,
}

/// Authenticate the caller of a `/mcp` entry.
///
/// Order matters, and it is the whole security argument of the feature:
///
/// 1. A request that OFFERS a credential is authenticated, full stop. A
///    bad, expired, disabled or malformed one is rejected — it never
///    falls through to the anonymous principal, which would silently
///    swap the caller's identity for a different grant.
/// 2. Only a request offering nothing at all consults the anonymous
///    configuration for the addressed entry.
/// 3. Anything else takes the standard extractor path, whose 401 (and
///    `missing_credentials` metric) is what the endpoint answered
///    before this feature existed.
///
/// Step 3 is also what keeps the registered server set invisible: the
/// scoped handler resolves the path's server only after this returns, so
/// an unknown server and a known-but-not-anonymous one both answer 401
/// to an anonymous prober, never 404.
async fn resolve_caller(
    state: &ProxyState,
    parts: &mut axum::http::request::Parts,
    scope: Option<&str>,
) -> Result<McpCaller, crate::error::ProxyError> {
    if !crate::auth::credential_offered(parts) {
        let snapshot = state.snapshot.load();
        if let Some(anon) = crate::mcp_auth::anonymous_entry(state, &snapshot, parts, scope) {
            // Publish the principal the way the extractor does, so the
            // extractors running after this one — `ClientContext` and
            // the `${request.api_key.*}` header templates — see the
            // caller without re-authenticating.
            anon.auth.publish(parts);
            // Including to the attribution cell, which the extractor path
            // below reaches on its own (AIBP-Cloud#1571).
            crate::attribution::note_authenticated(&anon.auth);
            return Ok(McpCaller {
                auth: anon.auth,
                anonymous_allowlist: Some(anon.allowlist),
            });
        }
    }
    let auth =
        <AuthenticatedKey as axum::extract::FromRequestParts<ProxyState>>::from_request_parts(
            parts, state,
        )
        .await?;
    Ok(McpCaller {
        auth,
        anonymous_allowlist: None,
    })
}

async fn serve(state: ProxyState, request: Request, scope: Option<String>) -> Response {
    // Authentication runs here rather than as an extractor because the
    // decision depends on which entry was addressed: a no-credential
    // request may be served anonymously on an entry configured for it
    // (AIBP-Cloud#1313). Every rejection comes from the extractor call in
    // `resolve_caller`, which writes its access-log line and request
    // metrics, as on every other extractor-denied route.
    let (mut parts, body) = request.into_parts();
    let caller = match resolve_caller(&state, &mut parts, scope.as_deref()).await {
        Ok(caller) => caller,
        Err(err) => return err.into_response(),
    };
    let McpCaller {
        auth,
        anonymous_allowlist,
    } = caller;
    let request_headers =
        crate::client_ip::capture_request_headers(&parts.headers, &state.snapshot.load());
    crate::attribution::note_request_headers(&request_headers);
    let request = Request::from_parts(parts, body);
    // #698: /mcp emits the same access log + request metrics as every other
    // handler — pre-fix the endpoint was invisible in both. One wrapper
    // around `dispatch` covers every early-return path (quota, guardrail
    // blocks, gateway errors) with the actual response status.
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
    let method = request.method().clone();
    // `dispatch` takes the key by value; the terminal emit below still needs
    // the caller's team / user labels (the handle is an `Arc` clone).
    let caller_auth = auth.clone();

    // The server a scoped entry named in its PATH, before the body is read
    // — a caller that hangs up mid-upload still files a row naming what it
    // addressed (AIBP-Cloud#1571). The method and tool follow once the
    // body has been parsed, inside `dispatch`.
    crate::attribution::note_mcp_call(scope.as_deref().unwrap_or_default(), "");

    let mut mcp_log = McpRequestLog::default();
    let response = dispatch(
        auth,
        anonymous_allowlist.as_ref(),
        scope.as_deref(),
        &state,
        request,
        &request_id,
        &request_headers,
        trace.as_ref(),
        &mut mcp_log,
    )
    .await;

    let elapsed = started.elapsed();
    let status = response.status().as_u16();
    // Bounded route template, mirroring `/a2a` (the per-request server is
    // on the usage event, not the access log).
    let endpoint = if scope.is_some() {
        "/mcp/{server}"
    } else {
        "/mcp"
    };
    let target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: method.as_str(),
        path: endpoint,
        status,
        latency: elapsed,
        duration: elapsed,
        provider: Some("mcp"),
        model: None,
        upstream_model: target.upstream_model(),
        provider_key_id: target.provider_key_id(),
        api_key_id: Some(&api_key_id),
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        request_id: &request_id,
        // `dispatch` renders its own `Response` rather than surfacing a
        // `ProxyError`, so there is no typed error to name here; the
        // request's terminal usage event names the failure on this line
        // when it is completed (`attribution::note_terminal_event`).
        error_kind: None,
        error: None,
        provider_request_id: None,
        served_by_model: None,
        routing_attempt_count: None,
        routing_fallback_count: None,
        // Complete by the time this runs: with `json_response = true` the
        // transport awaits the handler's terminal message before returning a
        // fully-buffered body, so `dispatch` has already read the counts.
        mcp: Some(mcp_log.fields()),
        cache: None,
        request_body_bytes: None,
        response_body_bytes: None,
    });
    crate::request_metrics::record(
        &state,
        endpoint,
        crate::request_metrics::Caller::new(&caller_auth),
        crate::request_metrics::Upstream {
            provider: "mcp",
            model: MCP_MODEL_LABEL,
            ..Default::default()
        },
        status,
        elapsed,
    );
    response
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    auth: AuthenticatedKey,
    anonymous_allowlist: Option<&McpServerAllowlist>,
    scope: Option<&str>,
    state: &ProxyState,
    request: Request,
    request_id: &str,
    request_headers: &BTreeMap<String, String>,
    trace: Option<&std::sync::Arc<aibp_obs::RequestTraceBundle>>,
    log: &mut McpRequestLog,
) -> Response {
    // One snapshot for the whole request: the scoped-server resolution below
    // and the gateway construction further down must see the same resource
    // set.
    let snapshot = state.snapshot.load();

    // Scoped endpoint: resolve the path's server before doing any work. A
    // disabled server is treated as absent — not served, same as the
    // aggregated endpoint skipping it (and same as `/a2a/:agent`).
    if let Some(server) = scope {
        let known = snapshot
            .mcp_servers
            .get_by_name(server)
            .is_some_and(|entry| entry.value.enabled);
        if !known {
            return (
                StatusCode::NOT_FOUND,
                format!("unknown MCP server: {server}"),
            )
                .into_response();
        }
    }

    // Buffer the body so the JSON-RPC method can be inspected, then rebuilt for
    // the gateway. The global body-limit layer has already capped the size.
    // `parts` is mutable so the input mask write-back below can refresh
    // Content-Length when it changes the body.
    let (mut parts, body) = request.into_parts();
    let bytes = match to_bytes(
        body,
        crate::error::body_read_cap(state.request_body_limit_bytes),
    )
    .await
    {
        Ok(bytes) => bytes,
        // A cap hit is a 413 in the standard envelope — consistent with
        // what the Content-Length middleware already answers on this
        // route; anything else reading the body is a client fault.
        Err(err) if crate::error::is_length_limit_error(&err) => {
            return crate::error::ProxyError::RequestTooLarge {
                limit_bytes: state.request_body_limit_bytes,
            }
            .into_response();
        }
        Err(_) => return (StatusCode::BAD_REQUEST, "invalid request body").into_response(),
    };

    let peek = serde_json::from_slice::<JsonRpcPeek>(&bytes).ok();

    let is_tool_call = peek.as_ref().and_then(|p| p.method.as_deref()) == Some("tools/call");
    // Recorded from the SAME parse the gates below use, and BEFORE the first
    // of them: one `/mcp` POST carries every operation, so a request the
    // protocol-version gate rejects needs the method on its line just as much
    // as one that reaches the gateway (#1181). The tool name is capped the
    // way the telemetry sinks cap it — it is caller-controlled and bounded
    // only by the body limit.
    log.method = peek
        .as_ref()
        .and_then(|p| p.method.as_deref())
        .map(truncate_for_log);
    log.tool = is_tool_call
        .then(|| {
            peek.as_ref()
                .and_then(|p| p.params.as_ref())
                .and_then(|p| p.name.as_deref())
                .map(truncate_for_log)
        })
        .flatten();
    // The same call, to the request's attribution cell, so a caller that
    // hangs up while the server is still working still files a row naming
    // what it called (AIBP-Cloud#1571). Split the way the gateway itself
    // splits it below, so the cancelled row and the completed one carry the
    // same two values rather than one carrying the namespaced spelling.
    // The name as PARSED, not `log.tool` — that one has been through
    // `truncate_for_log`, and the completed row is built from the untruncated
    // peek. The event's own sinks cap it.
    let called_tool = is_tool_call
        .then(|| {
            peek.as_ref()
                .and_then(|p| p.params.as_ref())
                .and_then(|p| p.name.as_deref())
        })
        .flatten();
    let (cancel_server, cancel_tool) = match (scope, called_tool) {
        // A scoped entry accepts the bare name AND the namespaced one, and
        // resolves both to the bare tool — so strip the prefix here too, or
        // a caller that spells it out files a row naming a tool the
        // completed row would have called something else.
        (Some(server), Some(tool)) => (
            server,
            aibp_mcp::strip_server_prefix(server, tool).unwrap_or(tool),
        ),
        (None, Some(tool)) => tool
            .split_once(aibp_mcp::TOOL_NAMESPACE_SEPARATOR)
            .unwrap_or(("", "")),
        (server, None) => (server.unwrap_or_default(), ""),
    };
    crate::attribution::note_mcp_call(cancel_server, cancel_tool);

    // Converge the accepted `MCP-Protocol-Version` set before any quota,
    // guardrail, or upstream work (AIBP-Cloud#1148). rmcp's own transport
    // check admits its whole hardcoded KNOWN_VERSIONS list — including
    // `2024-11-05`, whose HTTP+SSE transport this endpoint has never served —
    // and renders violations as a bare text/plain 400 outside the JSON-RPC
    // envelope. This gate rejects against the SAME list that `initialize`
    // negotiation and `server/discover` advertise, in the same envelope every
    // other synthesized `/mcp` error uses. An absent header passes: the
    // spec's backwards-compatibility rule (assume `2025-03-26`) applies
    // downstream.
    if let Some(response) = reject_unsupported_protocol_version(&parts.headers, peek.as_ref()) {
        return response;
    }

    // Resolve the called (server, tool) up front, owned, so it survives the
    // body being consumed when the request is rebuilt. Aggregated: split the
    // namespaced name. Scoped: the server comes from the path and the name is
    // the upstream's original one — stripped through the same primitive the
    // gateway parses with (`strip_server_prefix`), so quota and usage
    // attribute the same tool for both spellings and can never drift from
    // what actually dispatches.
    let (mcp_server, mcp_tool) = if is_tool_call {
        let name = peek
            .as_ref()
            .and_then(|p| p.params.as_ref())
            .and_then(|p| p.name.as_deref())
            .unwrap_or_default();
        match scope {
            Some(server) => {
                let bare = aibp_mcp::strip_server_prefix(server, name).unwrap_or(name);
                (server.to_string(), bare.to_string())
            }
            None => name
                .split_once(aibp_mcp::TOOL_NAMESPACE_SEPARATOR)
                .map(|(server, tool)| (server.to_string(), tool.to_string()))
                .unwrap_or_default(),
        }
    } else {
        (String::new(), String::new())
    };

    // Reuse the LLM path's rate-limit + budget gate on the unit of work, plus
    // the key's own limit for the MCP server this tool belongs to
    // (AIBP-Cloud#1079). The reservation is held for the duration of the call
    // and dropped after (no tokens to commit — a tool call carries no token
    // cost), which releases the concurrency slot. On 429 / budget-exceeded this
    // returns before any upstream is contacted — and the rejected call is still
    // recorded.
    let _reservation = if is_tool_call {
        match crate::quota::enforce_mcp(state, &snapshot, &auth, &mcp_server).await {
            Ok(reservation) => Some(reservation),
            Err(err) => {
                emit_tool_call_usage(
                    state,
                    &snapshot,
                    &auth,
                    request_id,
                    request_headers,
                    &mcp_server,
                    &mcp_tool,
                    err.status().as_u16(),
                    Duration::ZERO,
                    Some(&err),
                    Vec::new(),
                    crate::redact::RedactionCounts::new(),
                    /* guardrail_chain */ None,
                    None,
                    trace,
                    /* dispatched */ false,
                );
                return err.into_response();
            }
        }
    } else {
        None
    };

    // Resolve the guardrail chain once and run BOTH directions through the SAME
    // chain as LLM traffic: the tool arguments (input) before the call, and the
    // tool result (output) after. MCP has no model, so an empty `model_id`
    // never matches a Model-scoped guardrail; the called server's id carries
    // the MCP-side dimension instead, so env / mcp-server / api-key / team
    // scopes all apply. An unregistered server name (a malformed namespaced
    // tool) leaves the id empty and simply matches no MCP-server scope.
    // An empty chain short-circuits, keeping the no-guardrail path cheap (and
    // skipping the response buffering the output check needs).
    let rpc_id = peek.as_ref().and_then(|p| p.id.clone());
    let guardrail_chain = is_tool_call
        .then(|| {
            let mcp_server_id = snapshot
                .mcp_servers
                .get_by_name(&mcp_server)
                .map(|entry| entry.id.clone())
                .unwrap_or_default();
            let ctx = aibp_guardrails::RequestContext {
                passthrough_route_id: "",
                model_id: "",
                mcp_server_id: &mcp_server_id,
                api_key_id: &auth.entry.id,
                team_id: auth.key().team_id.as_deref(),
            };
            state.guardrail_index.resolve(&ctx)
        })
        .filter(|chain| !chain.is_empty());

    // Input guardrails: scan the tool arguments.
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    if let Some(chain) = &guardrail_chain {
        let args = peek
            .as_ref()
            .and_then(|p| p.params.as_ref())
            .and_then(|p| p.arguments.as_ref());
        // The argument VALUES, joined — the same shape the output side
        // hands the blob-check kinds, so neither direction feeds them the
        // tool's parameter names or JSON punctuation. A payload with no
        // string value falls back to the serialized arguments, as the
        // output side falls back to the serialized result.
        let args_text = args
            .map(|args| {
                let mut leaves = Vec::new();
                collect_string_leaves(args, &mut leaves);
                if leaves.is_empty() {
                    args.to_string()
                } else {
                    leaves.join("\n")
                }
            })
            .unwrap_or_default();
        let chat =
            aibp_gateway::ChatFormat::new("", vec![aibp_gateway::ChatMessage::user(args_text)]);
        // Segment-moderating members (custom scripts, Bedrock ANONYMIZE,
        // Presidio, Lakera, Aliyun AI) are consulted through the segment
        // pass below instead, and the local kinds (keyword, pii) through
        // the local pass right after — the same check/moderate split every
        // LLM family uses, so a member is never consulted (or billed)
        // twice per hook.
        let (verdict, hits) =
            aibp_guardrails::Guardrail::check_input_non_segment_observed(chain, &chat).await;
        monitor_hits.extend(hits);
        // Local pass over the leaves the mask write-back below rewrites,
        // plus the argument keys it cannot: run on the ORIGINAL body,
        // before any mask, so a block rule judges what the caller sent.
        let verdict =
            if verdict.is_block() || !aibp_guardrails::Guardrail::checks_local_segments(chain) {
                verdict
            } else {
                let (local, hits) =
                    check_local_json(chain, &bytes, tool_argument_path, args, args, true);
                monitor_hits.extend(hits);
                verdict.merged_with(local)
            };
        if let aibp_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                tool = %mcp_tool,
                reason = %reason,
                "guardrail blocked MCP tool call"
            );
            let refusal = crate::error::guardrail_block_error(
                "tool call",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            );
            emit_tool_call_usage(
                state,
                &snapshot,
                &auth,
                request_id,
                request_headers,
                &mcp_server,
                &mcp_tool,
                StatusCode::OK.as_u16(),
                Duration::ZERO,
                Some(&refusal),
                monitor_hits,
                crate::redact::RedactionCounts::new(),
                guardrail_chain.as_ref(),
                None,
                trace,
                /* dispatched */ false,
            );
            return jsonrpc_guardrail_block(
                rpc_id,
                "tool call",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            );
        }
    }

    // Content capture opt-in (AIBP-Cloud#1330): the largest cap any
    // full-content exporter requests, same gate as the LLM handlers.
    // Resolved before the write-backs so the response is buffered when
    // capture needs it even without a guardrail chain.
    let capture_cap = if is_tool_call {
        aibp_obs::content_capture_cap(
            snapshot
                .observability_exporters
                .entries()
                .iter()
                .map(|e| &e.value),
        )
    } else {
        None
    };

    // Input mask write-back (AIBP-Cloud#1330): rewrite the string leaves
    // under `params.arguments`, splicing on the raw bytes so every byte
    // outside a masked span reaches the gateway verbatim (`json_splice`).
    // Runs AFTER the block check — block rules judge the original text —
    // and only when the chain has a sync redactor (kind=pii mask rules).
    let mut redaction_counts = crate::redact::RedactionCounts::new();
    let bytes = match &guardrail_chain {
        Some(chain) if aibp_guardrails::Guardrail::redacts_input(chain) => {
            match rewrite_tool_arguments(chain, &bytes) {
                Ok(None) => bytes,
                Ok(Some((rewritten, counts))) => {
                    crate::redact::merge_counts(&mut redaction_counts, counts);
                    // The body length changed; the inner service must not
                    // trust a stale Content-Length.
                    parts.headers.insert(
                        axum::http::header::CONTENT_LENGTH,
                        axum::http::HeaderValue::from(rewritten.len()),
                    );
                    axum::body::Bytes::from(rewritten)
                }
                Err(err) => {
                    // Structurally impossible (the body already parsed as
                    // JSON for the peek) — fail closed rather than forward
                    // content the operator's mask policy should have hidden.
                    tracing::warn!(
                        tool = %mcp_tool,
                        error = %err,
                        "mcp input mask splice failed; blocking tool call",
                    );
                    let refusal = crate::error::guardrail_block_error(
                        "tool call",
                        None,
                        Some(crate::error::TAG_MASK_WRITEBACK_FAILED),
                    );
                    emit_tool_call_usage(
                        state,
                        &snapshot,
                        &auth,
                        request_id,
                        request_headers,
                        &mcp_server,
                        &mcp_tool,
                        StatusCode::OK.as_u16(),
                        Duration::ZERO,
                        Some(&refusal),
                        monitor_hits,
                        crate::redact::RedactionCounts::new(),
                        guardrail_chain.as_ref(),
                        None,
                        trace,
                        /* dispatched */ false,
                    );
                    return jsonrpc_guardrail_block(
                        rpc_id,
                        "tool call",
                        None,
                        Some(crate::error::TAG_MASK_WRITEBACK_FAILED),
                    );
                }
            }
        }
        _ => bytes,
    };
    // Async segment-moderation pass over the same `params.arguments`
    // string leaves the sync write-back covers (#1363): every
    // segment-moderating member decides — and masks — through here. The
    // pass reuses the byte-splice walker, so the scan slots and the
    // write-back slots are the same set by construction (no fourth text
    // shape; the aibp#1027 scan/rewrite divergence is not widened).
    let bytes = match &guardrail_chain {
        Some(chain) if aibp_guardrails::Guardrail::moderates_segments(chain) => {
            match moderate_tool_arguments(chain, &bytes, &mut monitor_hits, &mut redaction_counts)
                .await
            {
                SegmentPassOutcome::Keep => bytes,
                SegmentPassOutcome::Rewritten(rewritten) => {
                    parts.headers.insert(
                        axum::http::header::CONTENT_LENGTH,
                        axum::http::HeaderValue::from(rewritten.len()),
                    );
                    axum::body::Bytes::from(rewritten)
                }
                SegmentPassOutcome::Block {
                    guardrail_name,
                    unavailable,
                } => {
                    let refusal = crate::error::guardrail_block_error(
                        "tool call",
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    );
                    emit_tool_call_usage(
                        state,
                        &snapshot,
                        &auth,
                        request_id,
                        request_headers,
                        &mcp_server,
                        &mcp_tool,
                        StatusCode::OK.as_u16(),
                        Duration::ZERO,
                        Some(&refusal),
                        monitor_hits,
                        redaction_counts,
                        guardrail_chain.as_ref(),
                        None,
                        trace,
                        /* dispatched */ false,
                    );
                    return jsonrpc_guardrail_block(
                        rpc_id,
                        "tool call",
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    );
                }
            }
        }
        _ => bytes,
    };
    // Post-mask by construction: cloned AFTER the write-backs above, so a
    // capturing exporter can never archive a value the mask removed
    // (same ordering rule as the LLM path — mask first, capture after).
    let captured_args = capture_cap.map(|_| bytes.clone());

    // Scope the gateway to the tools this caller's key permits — resolved
    // from the key together with the environment/team MCP access policies —
    // so MCP tool access is governed by the same key object as LLM access.
    let acl = {
        let resolved = aibp_mcp::ToolAcl::resolve(&snapshot, &state.mcp_servers, auth.key());
        // The anonymous allowlist is a CEILING on the bound principal,
        // not just the entry gate. Applied here — one layer on the ACL
        // both endpoints share — it constrains `tools/list` and
        // `tools/call` alike, so an anonymous caller cannot reach an
        // unlisted server by naming `<server>__<tool>` on the
        // aggregated endpoint while its scoped entry stays closed.
        match anonymous_allowlist {
            Some(allowlist) => resolved.narrowed_to_allowlist(allowlist),
            None => resolved,
        }
    };
    // Read before the ACL moves into the gateway: which of the two reasons an
    // empty `tools/list` has is the one thing the counts alone cannot say.
    let acl_has_grant = acl.has_grant();
    // The agent's own inbound headers, forwarded to every registered
    // server whose `forward_client_headers` admits them — an internal
    // server that authorizes on the end user's own credential rather than
    // on the gateway's. Every server forwards nothing by default.
    //
    // Read off `parts` rather than the request that is about to be rebuilt
    // below: only `content-length` was ever rewritten, and that header is
    // never forwarded.
    let client_headers = parts.headers.clone();
    let caller_credentials = caller_credentials(&auth, &parts.headers);
    let gateway = match scope {
        // Same snapshot as the resolution above, so the entry is still there.
        Some(server) => match aibp_mcp::McpGateway::from_snapshot_scoped_for_request(
            &snapshot,
            server,
            Some(&client_headers),
            &caller_credentials,
            acl,
        ) {
            Some(gateway) => gateway,
            None => {
                return (
                    StatusCode::NOT_FOUND,
                    format!("unknown MCP server: {server}"),
                )
                    .into_response()
            }
        },
        None => aibp_mcp::McpGateway::from_snapshot_for_request(
            &snapshot,
            Some(&client_headers),
            &caller_credentials,
            acl,
        ),
    };
    // The single-server endpoint answers a token-exchange failure with an
    // HTTP status, which is where an MCP client looks for a sign-in
    // challenge. The opening request — `initialize`, or `server/discover`
    // for a handshake-free client — reaches no upstream on its own, so the
    // exchange is run for it here; every later operation records its
    // failure for the check after the transport ran. The aggregated
    // endpoint keeps absorbing a per-server failure (its tools drop out of
    // the list, a call to it fails as a tool error), so one server cannot
    // fail the whole surface.
    let token_exchange_failure = gateway.token_exchange_failure();
