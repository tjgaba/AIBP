//! aibp-proxy — client-facing proxy router (`:3000`).
//!
//! Mounts the OpenAI-compatible surface:
//! - `GET  /livez`
//! - `POST /v1/chat/completions` (streaming + non-streaming)
//!
//! Handlers run behind the [`AuthenticatedKey`] extractor which reads
//! the Bearer token (or `x-api-key` fallback) and looks the key up in
//! the current [`AibpSnapshot`]. Model authorisation is enforced per
//! request against `ApiKey::allowed_models`. Upstream calls are
//! dispatched through the [`aibp_gateway::Hub`] to the registered
//! `Bridge` for the Model's provider.
//!
//! Errors surface as OpenAI-style envelopes:
//!
//! ```json
//! {"error":{"message":"…","type":"…"}}
//! ```
//!
//! Status codes follow [`crate::error::ProxyError::status`] — spec §3 auth
//! rules (401/403), `Bridge` mapping preserves upstream 4xx and collapses
//! upstream 5xx to 502.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

mod a2a;
mod attempt;
mod attribution;
mod audio;
mod auth;
pub mod background;
pub mod budget;
mod cancel;
mod chat;
mod client_ip;
mod completions;
pub(crate) mod cooldown;
mod count_tokens;
mod decisions;
mod decisions_convert;
mod dispatch;
mod ebml;
mod effort_mapping;
mod embeddings;
mod ensemble;
mod error;
mod error_translate;
#[cfg(test)]
mod guardrail_blocked_telemetry;
#[cfg(test)]
mod guardrail_coverage;
mod guardrail_embedder;
mod guardrail_stream;
pub mod health;
mod held_content;
mod host;
mod http_client;
mod images;
mod images_edits;
mod jobs;
mod json_splice;
mod jwt;
mod jwt_index;
mod mcp;
mod mcp_auth;
mod messages;
mod model_echo;
mod model_resolve;
mod models;
mod operation;
mod passthrough_route;
mod policy_index;
mod quota;
mod realtime;
mod redact;
mod reject;
mod render;
mod request_body_account;
mod request_id;
mod request_metrics;
mod rerank;
mod responses;
mod responses_affinity;
mod responses_bridge;
mod rewrite;
mod routing;
mod semantic;
mod span_facts;
pub mod sse_keepalive;
mod state;
mod stream_timeout;
#[cfg(test)]
mod test_log;
mod token_estimate;
mod unsized_audio;
mod usage_attr;
/// The `model` metric label for a request that resolved no model. Exported
/// because the retirement sweep's liveness predicate lives in the server
/// crate and must recognise it as a placeholder — spelling it there as a
/// literal would let this constant change underneath it and start retiring
/// live series.
pub use usage_attr::UNRESOLVED_MODEL_LABEL;
mod util;
mod videos;

pub use auth::AuthenticatedKey;
pub use error::{ErrorEnvelope, ProxyError};
pub use health::{
    HealthTracker, LivezState, ModelRuntimeStatusTracker, RuntimeStatus, RuntimeStatusSnapshot,
};
pub use held_content::holdback_bytes;
pub use request_body_account::in_flight_request_bodies;
pub use request_id::DownstreamScheme;
pub use state::{CacheBackends, ProxyState, SemanticRedisCell};

use aibp_obs::{AccessLog, CancelledLabels};
use axum::extract::State;
use axum::http::{header, HeaderValue, Request};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{any, get, post};
use axum::Router;
use tower_http::set_header::SetResponseHeaderLayer;

/// Product token emitted in the `Server` response header. Format follows
/// RFC 9110 §10.2.4 (`product/version`) and matches the convention used
/// by adjacent gateways (APISIX, nginx, kong). Version is
/// [`aibp_core::BUILD_VERSION`]: the release tag on release builds,
/// `dev+sha-<sha>` or `dev` otherwise.
static SERVER_HEADER_VALUE: std::sync::LazyLock<HeaderValue> = std::sync::LazyLock::new(|| {
    HeaderValue::from_str(&format!("AIBP/{}", &*aibp_core::BUILD_VERSION))
        .expect("build version must be a valid ASCII header value")
});

/// Build the proxy router. Mounts `/livez` plus the
/// OpenAI-compatible proxy surface.
pub fn build_router(state: ProxyState) -> Router {
    let body_limit = state.request_body_limit_bytes;
    let router = Router::new()
        .route("/livez", get(livez))
        .route("/readyz", get(readyz))
        .route("/v1/models", get(models::list_models))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/v1/embeddings", post(embeddings::embeddings))
        .route("/v1/images/generations", post(images::image_generations))
        .route("/v1/images/edits", post(images_edits::image_edits))
        .route("/v1/messages", post(messages::messages))
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens::count_tokens),
        )
        .route("/v1/rerank", post(rerank::rerank))
        .route("/v1/systemone", post(decisions::systemone))
        .route("/v1/decisions", post(decisions::decisions))
        .route("/v1/responses", post(responses::responses))
        .route("/v1/audio/transcriptions", post(audio::transcriptions))
        .route("/v1/audio/translations", post(audio::translations))
        .route("/v1/audio/speech", post(audio::speech))
        // Unified video-generation surface (AIBP-Cloud#1118 Phase 1):
        // submit → poll → fetch. Auth/ACL/quota enforced inside the
        // handlers; the GET routes are exempt from model-level rate
        // limits by design (see videos.rs).
        .route("/v1/videos", post(videos::create_video))
        .route("/v1/videos/:id", get(videos::get_video))
        .route("/v1/videos/:id/content", get(videos::video_content))
        // OpenAI Realtime WebSocket relay (#721). Auth/ACL/quota are
        // enforced pre-upgrade inside the handler.
        .route("/v1/realtime", get(realtime::realtime))
        // Files / Batches / Fine-tuning jobs surface (#720). Provider
        // routing rides the gateway-encoded resource ids; see jobs.rs.
        .route(
            "/v1/files",
            post(jobs::create_file).get(jobs::list_files),
        )
        .route(
            "/v1/files/:id",
            get(jobs::get_file).delete(jobs::delete_file),
        )
        .route("/v1/files/:id/content", get(jobs::file_content))
        .route(
            "/v1/batches",
            post(jobs::create_batch).get(jobs::list_batches),
        )
        .route("/v1/batches/:id", get(jobs::get_batch))
        .route("/v1/batches/:id/cancel", post(jobs::cancel_batch))
        .route(
            "/v1/fine_tuning/jobs",
            post(jobs::create_ft_job).get(jobs::list_ft_jobs),
        )
        .route("/v1/fine_tuning/jobs/:id", get(jobs::get_ft_job))
        .route(
            "/v1/fine_tuning/jobs/:id/cancel",
            post(jobs::cancel_ft_job),
        )
        // RFC 9728 Protected Resource Metadata for the /mcp OAuth surface
        // (AIBP-Cloud#1143). Unauthenticated by design — discovery must
        // precede auth; 404 while the surface is dormant. Both the root
        // and the path-insertion form are served: spec-strict clients
        // resolve the latter, while several mainstream clients ignore
        // path segments and fetch the former. `any(...)` — not `get` —
        // so a dormant environment keeps answering the bare 404 axum's
        // fallback produced before these routes existed, for every
        // method; the handler does the GET/HEAD gate itself.
        .route(
            "/.well-known/oauth-protected-resource",
            any(mcp_auth::protected_resource_metadata),
        )
        .route(
            "/.well-known/oauth-protected-resource/mcp",
            any(mcp_auth::protected_resource_metadata),
        )
        // Downstream-facing MCP gateway. Authentication (AIBP API key or,
        // with trust providers configured, an IdP-issued JWT) is enforced
        // inside the handler via the `AuthenticatedKey` extractor.
        // `/mcp/{server}` is the single-server variant (original tool names);
        // the static `/mcp/` route wins over the param route for that path.
        // The nested router scopes the OAuth challenge middleware to the
        // whole /mcp surface — scoped endpoint included, since a standard
        // client may connect straight to `/mcp/{server}` and needs the same
        // `WWW-Authenticate` discovery hint from its 401 (AIBP-Cloud#1143).
        .merge(
            Router::new()
                .route("/mcp", any(mcp::mcp_endpoint))
                .route("/mcp/", any(mcp::mcp_endpoint))
                .route("/mcp/:server", any(mcp::mcp_scoped_endpoint))
                .route_layer(middleware::from_fn_with_state(
                    state.clone(),
                    mcp_auth::challenge_middleware,
                )),
        )
        // Downstream-facing A2A gateway. One route per registered agent; the
        // agent's card (with the service URL rewritten to the gateway) is served
        // at the RFC 8615 well-known path under it. Authentication (AIBP API
        // key) is enforced inside the handlers via `AuthenticatedKey`.
        .route("/a2a/:agent", post(a2a::a2a_endpoint))
        .route(
            "/a2a/:agent/.well-known/agent-card.json",
            get(a2a::a2a_agent_card),
        )
        // Path-prefix passthrough routes match here, AFTER every typed
        // route has had its chance — a route can never shadow the
        // gateway's own API. No-match requests keep the plain 404 inside
        // the handler.
        // Registered before the layers so fallback traffic gets the same
        // body-limit / telemetry / Server-header treatment as the routes.
        .fallback(passthrough_route::entry)
        // After every route is added: it applies only to the routes that
        // exist when it is called.
        .method_not_allowed_fallback(reject::method_not_allowed);
    let router = apply_shared_proxy_layers(router, &state, body_limit).with_state(state.clone());

    // The host-dispatch target: the same fallback handler behind the SAME
    // shared layer stack, so a foreign-host request keeps the body-limit
    // fast path, the in-flight/cancel telemetry, and the Server-header
    // override — dispatching to the bare handler would silently shed all
    // three (and let an upstream Server header leak through).
    let host_entry_stack = apply_shared_proxy_layers(
        Router::new().fallback(passthrough_route::entry),
        &state,
        body_limit,
    )
    .with_state(state.clone());

    // Host-based passthrough-route dispatch. A request whose `Host`
    // matches an enabled route's `hosts` was never addressed to this
    // gateway's own API (forward-proxy traffic delivered with the
    // original host), so it must not fall into a typed route that
    // happens to share the path. URL rewriting runs before this dispatch,
    // so both host and path routes see the rewritten URI.
    // Wrapped unconditionally: routes arrive dynamically via the
    // snapshot, and the per-request probe is one arc-swap load plus a
    // scan of the (typically tiny) route table. Matched requests go to
    // `host_entry_stack`, which carries the same shared layers as the
    // main stack (see above).
    let router = Router::new()
        .fallback_service(router)
        .layer(middleware::from_fn_with_state(
            (state.clone(), host_entry_stack),
            passthrough_route::host_dispatch,
        ));

    // Pre-routing URL rewriting (`proxy.url_rewrites`). `Router::layer`
    // middleware runs AFTER route matching, so a URI rewritten there could
    // never change which route matches. Wrapping the whole router as the
    // fallback of an outer router — whose "routing" trivially resolves to
    // that fallback — gives the rewrite layer a genuine pre-routing seat:
    // it mutates the URI, then the inner router matches on the rewritten
    // path. Built only when rules are configured, so the default path pays
    // nothing. See rewrite.rs.
    let router = if state.url_rewrites.is_empty() {
        router
    } else {
        Router::new()
            .fallback_service(router)
            .layer(middleware::from_fn_with_state(
                state.clone(),
                rewrite::rewrite_request_uri,
            ))
    };

    // Outermost: mint the request id into the request extensions
    // before any handler/extractor runs — including the rewrite layer,
    // whose fired/failed log lines must carry the request span — and
    // stamp it onto every response (including the short-circuited 4xx
    // from the layers above) so the whole proxy family carries
    // `x-aibp-request-id` and it equals the telemetry request_id. See
    // request_id.rs.
    router.layer(middleware::from_fn_with_state(
        state,
        request_id::ensure_request_id,
    ))
}

/// The per-request layers every proxy-listener path shares, applied to the
/// main route stack AND the host-dispatch entry stack so the two cannot
/// drift (a layer added to one but not the other silently exempts
/// foreign-host traffic from it). Innermost→outermost:
///
/// - `DefaultBodyLimit`: wire the configured cap into axum's request-body
///   extractor chain (`Json<T>` defers to `Bytes`, which honors this
///   layer). Without it, axum 0.7 falls back to its built-in 2 MiB
///   default, which silently rejects bodies in the 2 MiB-to-cap band with
///   a stock `BytesRejection` (NOT the OpenAI envelope). `0` = no cap —
///   `disable()` rather than omitting the layer, because omitting it
///   would fall back to axum's 2 MiB, not to "unlimited".
/// - `enforce_request_body_limit`: short-circuits the Content-Length-known
///   oversize case ahead of the extractors; the extractor-chain layer
///   above catches chunked / size-mismatched bodies.
/// - `record_request_telemetry`: one layer for both per-request telemetry
///   guards — the in-flight gauge and the client-cancel recorder. Sits
///   outside the body-limit layers so a hang-up during body upload is
///   captured too, and inside `ensure_request_id` so the emitted line
///   carries the same request id the caller was handed.
/// - `SetResponseHeaderLayer(Server)`: identify the data plane on every
///   response, including error envelopes and short-circuited responses.
///   `overriding` (vs `if_not_present`) ensures the gateway's identity is
///   authoritative — any Server header set by inner handlers or proxied
///   from an upstream is replaced, so client-visible Server never leaks
///   provider identity.
fn apply_shared_proxy_layers(
    router: Router<ProxyState>,
    state: &ProxyState,
    body_limit: usize,
) -> Router<ProxyState> {
    router
        .layer(if body_limit > 0 {
            axum::extract::DefaultBodyLimit::max(body_limit)
        } else {
            axum::extract::DefaultBodyLimit::disable()
        })
        .layer(middleware::from_fn_with_state(
            state.clone(),
            enforce_request_body_limit,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            record_request_telemetry,
        ))
        .layer(SetResponseHeaderLayer::overriding(
            header::SERVER,
            SERVER_HEADER_VALUE.clone(),
        ))
}

/// Collapse a raw request path to a fixed route template so metric labels
/// stay bounded regardless of caller-supplied path segments. Keep this
/// allowlist in sync with the routes registered in `build_router`; any
/// unrecognized path (including unmatched 404s) maps to `"other"`.
fn normalize_endpoint_label(path: &str) -> &'static str {
    match path {
        "/livez" => "/livez",
        "/readyz" => "/readyz",
        "/v1/models" => "/v1/models",
        "/.well-known/oauth-protected-resource" => "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp" => "/.well-known/oauth-protected-resource/mcp",
        "/v1/chat/completions" => "/v1/chat/completions",
        "/v1/completions" => "/v1/completions",
        "/v1/embeddings" => "/v1/embeddings",
        "/v1/images/generations" => "/v1/images/generations",
        "/v1/images/edits" => "/v1/images/edits",
        "/v1/messages" => "/v1/messages",
        "/v1/messages/count_tokens" => "/v1/messages/count_tokens",
        "/v1/rerank" => "/v1/rerank",
        "/v1/systemone" => "/v1/systemone",
        "/v1/decisions" => "/v1/decisions",
        "/v1/responses" => "/v1/responses",
        "/v1/audio/transcriptions" => "/v1/audio/transcriptions",
        "/v1/audio/translations" => "/v1/audio/translations",
        "/v1/audio/speech" => "/v1/audio/speech",
        "/v1/videos" => "/v1/videos",
        "/mcp" | "/mcp/" => "/mcp",
        "/v1/realtime" => "/v1/realtime",
        "/v1/files" => "/v1/files",
        "/v1/batches" => "/v1/batches",
        "/v1/fine_tuning/jobs" => "/v1/fine_tuning/jobs",
        // `/v1/videos/:id` and `/v1/videos/:id/content` collapse together:
        // the id is the only thing that varies and neither is worth its own
        // series.
        _ if path.starts_with("/v1/videos/") => "/v1/videos/:id",
        _ if path.starts_with("/v1/files/") => "/v1/files/:id",
        _ if path.starts_with("/v1/batches/") => "/v1/batches/:id",
        _ if path.starts_with("/v1/fine_tuning/jobs/") => "/v1/fine_tuning/jobs/:id",
        _ if path.starts_with("/mcp/") => "/mcp/{server}",
        // The agent card is discovery, not an agent call: its own series,
        // so card fetches do not count as (or time) `/a2a` traffic.
        _ if path.starts_with("/a2a/") && path.ends_with("/.well-known/agent-card.json") => {
            "/a2a/{agent}/.well-known/agent-card.json"
        }
        _ if path.starts_with("/a2a/") => "/a2a",
        // Any path-prefix route an operator claims under this namespace
        // labels as the passthrough_route family; unclaimed paths reach
        // the router's miss path and are labelled here only by the
        // pre-routing in-flight gauge, which must stay bounded (#451).
        _ if path.starts_with("/passthrough/") => "/passthrough_route",
        _ => "other",
    }
}

/// Protocol family a route speaks, keyed off the normalized endpoint label.
/// Shared by the in-flight gauge and the detailed request families
/// (`request_metrics`) so the two can't disagree.
fn inbound_protocol_for_endpoint(endpoint: &str) -> &'static str {
    if endpoint == "/v1/messages" || endpoint == "/v1/messages/count_tokens" {
        "anthropic"
    } else if endpoint == "/mcp" || endpoint == "/mcp/{server}" {
        "mcp"
    } else if endpoint == "/a2a" || endpoint == "/a2a/{agent}/.well-known/agent-card.json" {
        "a2a"
    } else if endpoint == "/v1/realtime" {
        "realtime"
    } else if endpoint == "/passthrough_route" {
        // Whatever API a route relays, it is not the gateway's own OpenAI
        // surface — and the usage event already tags these rows
        // `passthrough`, so labelling the metric `openai` put the two
        // halves of one request on different protocols.
        "passthrough"
    } else {
        "openai"
    }
}

struct InFlightGuard {
    metrics: std::sync::Arc<aibp_obs::Metrics>,
    /// Bounded route template + protocol family — both `'static` by
    /// construction (`normalize_endpoint_label` /
    /// `inbound_protocol_for_endpoint`), so the guard owns no
    /// allocations.
    endpoint: &'static str,
    inbound_protocol: &'static str,
}

impl InFlightGuard {
    fn new(
        metrics: std::sync::Arc<aibp_obs::Metrics>,
        endpoint: &'static str,
        inbound_protocol: &'static str,
    ) -> Self {
        metrics.increment_proxy_in_flight(endpoint, inbound_protocol);
        Self {
            metrics,
            endpoint,
            inbound_protocol,
        }
    }
}

/// Holds the process-wide drain count up for one request.
///
/// Deliberately separate from [`InFlightGuard`]: that one feeds
/// `aibp_proxy_in_flight_requests` and keeps its established semantics of
/// ending when the handler returns, so the published gauge does not shift
/// meaning. The drain gate has to span the **response body** instead — a
/// streaming body is polled after the middleware returns, so a guard
/// released there would read zero while SSE bytes are still flowing and
/// let the shutdown coordinator close the listener under exactly the
/// traffic the drain window exists to protect.
pub(crate) struct DrainGuard {
    livez: std::sync::Arc<health::LivezState>,
}

impl DrainGuard {
    pub(crate) fn new(livez: std::sync::Arc<health::LivezState>) -> Self {
        livez.enter();
        Self { livez }
    }
}

impl Drop for DrainGuard {
    fn drop(&mut self) {
        self.livez.leave();
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.metrics
            .decrement_proxy_in_flight(self.endpoint, self.inbound_protocol);
    }
}

/// nginx's non-standard "client closed request" status, used here purely
/// as a recorded outcome — nothing is ever sent to a caller that already
/// hung up. LiteLLM reports the same event as 499, so an operator running
/// both reads one number.
pub(crate) const CLIENT_CLOSED_REQUEST: u16 = 499;

/// `error_class` for an abandoned request, mirroring LiteLLM's
/// `ClientDisconnected` error class.
const CLIENT_DISCONNECTED_KIND: &str = "client_disconnected";

/// One middleware for both per-request telemetry guards: the in-flight
/// gauge and the client-cancel recorder. The two used to be separate
/// layers; they sit at the same position in the stack with nothing
/// between them, so a single layer arms both and the per-request boxed
/// service hop (and one of two route-normalize calls) disappears.
///
/// In-flight gauge: incremented before the inner service runs,
/// decremented on guard drop — including cancellation.
///
/// Client-cancel: records a request whose caller hung up before the
/// response head was written. Every endpoint logs, meters and emits its
/// usage events at the end of its own handler — 29 `emit_access_log`
/// call sites across 12 modules. When the client disconnects first,
/// axum drops the handler future and *none* of that code runs: the
/// request leaves no access-log line, no usage event and no metric. It
/// is invisible exactly where an operator most needs it, because the
/// usual reason a caller gives up is a long time-to-first-token.
///
/// So the guard writes all three: the line, the metric, and the
/// request's usage events (`crate::cancel`) — the attempts that had
/// already failed, then a terminal `499`. Everything it needs comes off
/// the request's attribution cell, which the handlers fill at
/// chokepoints they already pass through. The LINE is written only when
/// no response head went out at all; past that point the handler has
/// written the request's line already, and the guard adds the row alone.
///
/// A cancelled future is only observable from `Drop`, so arm a guard,
/// disarm it once the inner service yields a response, and emit from
/// `Drop` when it is still armed. Doing it in one layer rather than in
/// each handler also keeps the endpoint family from drifting the way the
/// request-id header did before `ensure_request_id` (see request_id.rs).
/// On cancellation the in-flight guard (declared later) drops first,
/// then the cancel guard emits — the same order the nested layers
/// produced.
///
/// This is NOT the streaming-disconnect path: once SSE bytes flow the
/// response head is already committed, so the handler has logged and the
/// per-stream `Drop` guard emits the usage event (see
/// `chat::build_sse_stream`). Response bodies are polled after this
/// middleware has returned, so a mid-stream hang-up finds the guard in
/// its body phase, sees the body was polled, and is not double-counted
/// here.
///
/// What the guard does still owe after the head is the window before
/// that first poll: those stream guards are built INSIDE the stream's
/// generator, which first runs on the first poll, so a body dropped
/// before it emits nothing anywhere. The guard rides the body precisely
/// to cover that window — see `GuardPhase` and `TelemetryBody`.
///
/// All three shapes report `499` with `error_class =
/// "client_disconnected"`; only the message says where the caller left.
/// The LINE says the same, because a streaming handler does not write it
/// at all: it parks it on the request's cell
/// (`attribution::PendingAccessLog`) and whichever terminal emitter ends
/// the request completes it, with that emitter's status and message. One
/// line per request, in every ending.
///
/// The layer also counts the request and response body bytes the access
/// log reports (`RequestBodyCounter`, `TelemetryBody::poll_frame`), and the
/// guard is what WRITES the request's line: every emitter leaves it on the
/// cell (`attribution::emit_access_log`), and the guard writes it when it
/// drops — the body fully handed to the server or dropped, or no head at
/// all — which is the first moment both sizes are final.
async fn record_request_telemetry(
    State(state): State<ProxyState>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    // Normalize to a bounded route template BEFORE using the path as a
    // metric label. This middleware runs before authentication and before
    // route matching, so the raw `request.uri().path()` is fully
    // attacker-controlled — the `/passthrough/:provider/*rest` wildcard
    // suffix (or any 404 path) would otherwise let an unauthenticated
    // caller mint unbounded Prometheus time series (#451).
    let endpoint = normalize_endpoint_label(request.uri().path());
    let version = request.version();
    // The cell the handler fills in as it resolves the model and picks a
    // target, so this layer can attribute a cancelled request to them
    // (AIBP-Cloud#1317). Installed here because a cancelled handler
    // future never gets to hand anything back.
    let attribution = std::sync::Arc::new(attribution::RequestAttribution::with_response_headers(
        client_ip::exported_header_names(&state.snapshot.load(), true),
    ));
    // The access-log line is held on the cell until the guard below finishes
    // the request, which is when both body sizes are known. Written in the
    // request span this middleware runs in, since the guard writes it from
    // `Drop`.
    attribution.track(tracing::Span::current());
    let request = request.map(|body| {
        axum::body::Body::new(RequestBodyCounter {
            inner: body,
            cell: attribution.clone(),
        })
    });
    let mut guard = ClientCancelGuard {
        phase: GuardPhase::Head,
        state: state.clone(),
        attribution: attribution.clone(),
        endpoint,
        method: request.method().clone(),
        uri: request.uri().clone(),
        request_id: request
            .extensions()
            .get::<request_id::RequestId>()
            .map(|id| id.0.clone())
            .unwrap_or_default(),
        // Read here rather than off the `ClientContext`, which `/mcp` and
        // `/a2a` never build — a cancelled request on those routes would
        // otherwise be the only one of its family with no trace.
        trace: request
            .extensions()
            .get::<std::sync::Arc<aibp_obs::RequestTraceBundle>>()
            .cloned(),
        started: std::time::Instant::now(),
    };
    let _in_flight = InFlightGuard::new(
        state.metrics.clone(),
        endpoint,
        inbound_protocol_for_endpoint(endpoint),
    );
    let drain = DrainGuard::new(state.livez.clone());
    // Arrival is only logged while draining, where it is the one window in
    // which a request can leave no trace at all: everything else this
    // gateway writes about a request is written when the request ENDS, and
    // a request still running when the platform's grace period expires
    // never gets there. Its `peer` and ids come from the request span
    // (see request_id.rs), which is what makes the line joinable to the
    // fronting proxy's record of the same request. No line is added to
    // steady-state logging.
    //
    // The health endpoints are excluded because they are served on THIS
    // listener and the platform keeps probing them right through the
    // drain — the shipped chart every 3s and 10s — so including them would
    // bury the handful of real arrivals under a probe every few seconds.
    // A probe always reaches its completion line anyway, which is the
    // reason this line exists for anything else.
    //
    // `path` is caller-controlled, so it is recorded as a string: that
    // renders it quoted and escaped, the same way the access log writes
    // it, rather than raw into a space-delimited line.
    if state.livez.is_shutting_down() && !matches!(endpoint, "/livez" | "/readyz") {
        tracing::info!(
            method = %request.method(),
            path = request.uri().path(),
            "request arrived while draining"
        );
    }
    let mut response = attribution::scope(attribution, next.run(request)).await;
    // The head exists; from here the guard rides the body (see `GuardPhase`).
    guard.attribution.note_head_written();
    capture_streamed_output(&state, endpoint, &response, &guard.attribution);
    guard.phase = GuardPhase::Body {
        owed: response.status().is_success()
            && http_body::Body::size_hint(response.body())
                .exact()
                .is_none(),
        polled: false,
    };
    // Sampled AFTER the handler, not before: a request that arrived just
    // ahead of the signal and finished inside the window is riding one of
    // the pooled connections that most needs retiring.
    if state.livez.is_shutting_down() {
        retire_connection(&version, &mut response);
    }
    hold_until_body_done(response, drain, guard)
}

/// Arm the structured output capture of a streamed model response (see
/// `aibp_obs::output`): the frames are read as the caller receives them,
/// which is after every output guardrail has masked them, and the request's
/// terminal usage event takes the result (`usage_attr::emit_usage`). Keyed
/// on the route rather than on each handler, so the native and the bridged
/// branches of a family cannot differ in what they capture.
fn capture_streamed_output(
    state: &ProxyState,
    endpoint: &str,
    response: &Response,
    cell: &attribution::RequestAttribution,
) {
    let wire = match endpoint {
        "/v1/chat/completions" => aibp_obs::OutputWire::OpenAiChat,
        "/v1/messages" => aibp_obs::OutputWire::AnthropicMessages,
        "/v1/responses" => aibp_obs::OutputWire::OpenAiResponses,
        _ => return,
    };
    let is_sse = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    if !is_sse || !response.status().is_success() {
        return;
    }
    if wire == aibp_obs::OutputWire::OpenAiResponses {
        cell.observe_responses_finish();
    }
    let snapshot = state.snapshot.load();
    let exporters = snapshot.observability_exporters.entries();
    if let Some(cap) = aibp_obs::content_capture_cap(exporters.iter().map(|e| &e.value)) {
        cell.capture_stream_output(aibp_obs::OutputCollector::new(wire, cap as usize));
    }
}

/// Move `drain` and the cancel guard into the response body, so the drain
/// count stays raised until the body is fully written — or dropped, when
/// the client hangs up — and so the guard can see whether the body was ever
/// read (see `GuardPhase::Body`).
fn hold_until_body_done(
    response: Response,
    drain: DrainGuard,
    guard: ClientCancelGuard,
) -> Response {
    let (parts, body) = response.into_parts();
    let body = axum::body::Body::new(TelemetryBody {
        inner: Some(body),
        _drain: drain,
        guard,
    });
    Response::from_parts(parts, body)
}

/// The response body with the request's two lifetime-scoped telemetry
/// guards attached.
///
/// It exists for the one thing a mapped body cannot observe: whether the
/// body was ever POLLED. A streaming family emits its usage event from a
/// `Drop` guard built inside the stream's own generator, and that generator
/// first runs on the body's first poll — so a body dropped before it
/// (the client went away between the head being handed to hyper and hyper
/// asking for the first frame) emitted nothing at all, and the request left
/// a `200` access-log line and no usage row (AIBP-Cloud#1571). One poll,
/// even one that returns `Pending`, means the generator exists and owns the
/// emission; no poll means the guard does.
struct TelemetryBody {
    /// `None` only inside [`Drop`], which takes the body out to drop it
    /// inside the request's attribution scope.
    inner: Option<axum::body::Body>,
    _drain: DrainGuard,
    guard: ClientCancelGuard,
}

impl Drop for TelemetryBody {
    fn drop(&mut self) {
        // Drop the inner body FIRST, and inside the request's own
        // attribution cell. Two families (`/a2a` streaming, passthrough)
        // build their stream's terminal emitter outside the generator, so
        // it fires even on a body nobody polled — and running that drop in
        // scope is what lets it say so (`attribution::note_usage_emitted`),
        // which the guard below reads before deciding it owes a row. The
        // guard is a field, so it drops after this runs.
        if let Some(inner) = self.inner.take() {
            attribution::sync_scope(&self.guard.attribution, move || drop(inner));
        }
    }
}

impl axum::body::HttpBody for TelemetryBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = &mut *self;
        if let GuardPhase::Body { polled, .. } = &mut this.guard.phase {
            *polled = true;
        }
        // Poll the stream inside the request's own attribution cell. The
        // body is driven by the server long after the middleware returned,
        // so without this the generator's end-of-stream emitter — which is
        // where a streamed request's terminal usage event AND its
        // access-log line go out (AIBP-Cloud#1571) — would run with no
        // cell to read the parked line from, and a delivered stream would
        // log nothing at all. `Drop` covers the abandoned endings; this
        // covers the delivered one.
        let cell = &this.guard.attribution;
        let polled = match this.inner.as_mut() {
            Some(inner) => {
                attribution::sync_scope(cell, || std::pin::Pin::new(inner).poll_frame(cx))
            }
            None => std::task::Poll::Ready(None),
        };
        // The access log's `response_body_bytes`: counted here, outside every
        // wrapper a handler puts on its body, so SSE framing and keep-alive
        // heartbeats are in it — it is what the server was handed.
        if let std::task::Poll::Ready(Some(Ok(frame))) = &polled {
            if let Some(data) = frame.data_ref() {
                cell.add_response_bytes(data.len() as u64);
                cell.observe_response_output(data);
            }
        }
        polled
    }

    // `size_hint` is deliberately NOT forwarded, matching the `map_frame`
    // wrapper this replaces: `MapFrame` does not override it either, so every
    // response leaving this middleware has always had an unknown size and
    // been framed chunked unless its handler set `Content-Length` itself.
    // Forwarding it here would change the framing of every response on the
    // listener — a wire-visible change that has nothing to do with
    // telemetry. (`owed` reads the hint off the INNER body, before the
    // wrap, so it is unaffected.)

    fn is_end_stream(&self) -> bool {
        self.inner.as_ref().is_none_or(|b| b.is_end_stream())
    }
}

/// The request body, counting what the gateway reads of it for the access
/// log's `request_body_bytes`. Wrapped outermost, so the count is the bytes
/// taken off the wire whatever reads them — an extractor, a relay to the
/// upstream, or a drain.
struct RequestBodyCounter {
    inner: axum::body::Body,
    cell: std::sync::Arc<attribution::RequestAttribution>,
}

impl axum::body::HttpBody for RequestBodyCounter {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = &mut *self;
        let polled = std::pin::Pin::new(&mut this.inner).poll_frame(cx);
        match &polled {
            std::task::Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    this.cell.add_request_bytes(data.len() as u64);
                }
                if this.inner.is_end_stream() {
                    this.cell.note_request_complete();
                }
            }
            std::task::Poll::Ready(None) => this.cell.note_request_complete(),
            _ => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

/// Ask an HTTP/1.1 client to retire this connection once the response is
/// read, by answering `Connection: close`.
///
/// The gateway keeps accepting through the drain window, so a client that
/// pools connections would otherwise hold idle ones open right up to the
/// moment the listener closes — and a request dispatched onto one of those
/// in that instant dies with no response, which is how a graceful shutdown
/// still surfaces as a 502/503 upstream-reset at the caller. Retiring them
/// as they are used means there is nothing idle left to lose.
///
/// It cannot retire a stream that was ALREADY RUNNING when the signal
/// landed, and no change to this function can. This mutates a response
/// the middleware still holds, so a streamed response whose handler
/// returns DURING the drain does get the header like any other; what it
/// cannot reach is a head that already went out. A stream is where that
/// matters, because its connection then stays busy for minutes while the
/// drain runs, whereas a buffered response's connection comes back for
/// the next request and is retired on that one (AIBP-Cloud#1394).
/// Retiring the still-running ones is the listener's shutdown to do, not
/// this header's.
///
/// HTTP/2 forbids this header (RFC 9113 §8.2.2 — it is connection-specific)
/// and has no header in its place, so nothing added to the response here
/// can reach an h2 peer. Its retirement signal is GOAWAY, a
/// connection-level frame, and the listener sends it when the drain
/// starts — see `serve_connection` in the aibp-server binary
/// (AIBP-Cloud#1395).
///
/// A 101 is left alone: its `Connection: upgrade` is what completes the
/// handshake (RFC 6455 §4.1), and the upgraded connection is no longer
/// HTTP, so there is nothing left for `close` to retire.
fn retire_connection(version: &axum::http::Version, response: &mut Response) {
    if *version == axum::http::Version::HTTP_2
        || *version == axum::http::Version::HTTP_3
        || response.status() == axum::http::StatusCode::SWITCHING_PROTOCOLS
    {
        return;
    }
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
}

/// How far the request had got when the guard was dropped — which is what
/// decides whether the guard owes it a record, and which of the two
/// caller-walked-away shapes that record describes.
enum GuardPhase {
    /// The handler future is still running. A drop here is the head-phase
    /// cancel: no response head was ever produced, so nothing else wrote
    /// anything about this request at all.
    Head,
    /// The handler produced a response and the guard now rides its body.
    ///
    /// `owed` says whether the request can still owe a record at all. Only
    /// an open-ended body can: one whose length was already known when the
    /// head went out was produced in full by a handler that therefore also
    /// finished its telemetry, and a response that FAILED wrote its own
    /// record on the way out. Neither is made any less complete by a caller
    /// that never reads it — a `HEAD` request and a discarded response both
    /// land here on every route.
    ///
    /// `polled` is the interlock. A body that was polled at least once has
    /// started its own stream generator, whose `Drop` emitter owns the
    /// request's terminal event from then on (that is the mid-stream
    /// shape); a body dropped without a single poll started nothing, so
    /// the guard is again the only thing that can speak for the request.
    Body { owed: bool, polled: bool },
}

struct ClientCancelGuard {
    /// See [`GuardPhase`]. Advanced from `Head` to `Body` the moment the
    /// inner service returns.
    phase: GuardPhase,
    /// Held for the metrics sink AND the snapshot the attribution labels
    /// are resolved against at drop time.
    state: ProxyState,
    /// What the cancelled request had resolved before the caller hung up.
    attribution: std::sync::Arc<attribution::RequestAttribution>,
    /// Bounded route template — safe as a metric label (#451).
    endpoint: &'static str,
    method: axum::http::Method,
    /// `Uri` clones are reference-counted internally; the path is only
    /// read on the cancel path, so the happy path pays no formatting.
    uri: axum::http::Uri,
    request_id: String,
    /// The request's trace bundle, so the guard's own events land under the
    /// trace the rest of the request reports.
    trace: Option<std::sync::Arc<aibp_obs::RequestTraceBundle>>,
    started: std::time::Instant,
}

impl Drop for ClientCancelGuard {
    fn drop(&mut self) {
        // A panicking handler also leaves the guard armed — its future is
        // dropped mid-unwind exactly like a cancelled one. Attributing that
        // to the caller would be wrong twice over: it fabricates a client
        // disconnect that never happened, and it buries the panic under a
        // benign-looking 499. A panic has its own signal (tokio surfaces the
        // task failure and hyper drops the connection), so stay silent and
        // let that stand. Emitting here would also risk a double panic,
        // which aborts the process.
        //
        // A line the handler already produced before panicking is still
        // written, as it was when handlers wrote their lines themselves.
        if !std::thread::panicking() {
            self.record_cancel();
        }
        // The request is over — its body fully handed to the server or
        // dropped, or no head at all — so the body sizes are final: write
        // the line every path above left on the cell.
        self.attribution.finish();
    }
}

impl ClientCancelGuard {
    /// What a request the caller walked away from owes, if anything — see
    /// [`GuardPhase`].
    fn record_cancel(&mut self) {
        let phase = match self.phase {
            GuardPhase::Head => cancel::Phase::BeforeHead,
            // The body was read: whatever the response owed, its own
            // stream guard owns (the mid-stream shape). Not this guard's.
            GuardPhase::Body { polled: true, .. } => return,
            GuardPhase::Body { owed: false, .. } => return,
            // A `HEAD` response carries no body BY PROTOCOL: hyper drops it
            // without a poll on every such request, whatever the handler
            // built. That is the protocol working, not a caller walking
            // away — and on a route that relays an open-ended body there is
            // nothing else to tell the two apart, so a client sizing a
            // download before fetching it would raise the cancel counter on
            // every probe.
            GuardPhase::Body { .. } if self.method == axum::http::Method::HEAD => return,
            // …and nothing at all on a route that files no usage row, where
            // the line and the counter would be its whole record — one an
            // operator cannot find in the usage log by its `request_id`,
            // which is the shape this change exists to remove. The HEAD
            // phase keeps its line on such a route, because there the
            // request produced no record anywhere else either.
            // (`/v1/videos/:id/content` is the live case: it relays an
            // open-ended body and was metered by the submission.)
            GuardPhase::Body { .. }
                if crate::operation::surface_for_endpoint(self.endpoint).is_none() =>
            {
                return
            }
            GuardPhase::Body { .. } => cancel::Phase::BeforeBody,
        };
        let latency = self.started.elapsed();
        let resolved = self.attribution.get();
        let cancel_ctx = self.attribution.take_cancel_context();
        // A response whose handler already wrote the request's terminal
        // event is complete; a caller that never reads it has not made it
        // any less complete. `cancel::emit` refuses to double the EVENT on
        // its own, but the line and the counter below have no such check —
        // and an open-ended body does not tell the two apart, because a
        // family may relay one while metering at its own tail, before the
        // bytes flow.
        if matches!(phase, cancel::Phase::BeforeBody) && cancel_ctx.emitted_terminal {
            return;
        }
        // The head phase builds its OWN line, because the handler normally
        // never reached the tail that would have parked one. The body phase
        // does not: a streamed response left its line on the cell, and that
        // line rides the terminal usage event below, carrying the same
        // `499` and the same message. Building a second one here would make
        // one request read as two.
        //
        // "Normally" is why the head phase asks as well. A streaming family
        // parks its line at its tail and can still be cancelled at the next
        // await — chat peeks the rate limiter there, to fill the
        // `x-ratelimit-*` headers — which lands here with the line already
        // parked. That line is the fuller one (it names the model, the
        // target and the routing counts) and `cancel::emit` below writes it
        // under this same `499`, so this one stands down. It cannot fall
        // between the two: a parked line means the request authenticated on
        // a metering surface, which is exactly the gate `cancel::emit`
        // applies before it emits the terminal event that carries the line.
        if matches!(phase, cancel::Phase::BeforeHead) && !self.attribution.has_pending_access_log()
        {
            let target = attribution::AccessLogTarget::from_resolved(resolved.clone());
            let line = AccessLog {
                method: self.method.as_str(),
                path: self.uri.path(),
                status: CLIENT_CLOSED_REQUEST,
                latency,
                // Nothing was ever delivered, so what the caller waited for
                // IS how long the request ran.
                duration: latency,
                // The log line takes the RAW names: it is bounded by request
                // volume, not by label cardinality, so it can say exactly
                // which target the abandoned request was waiting on.
                provider: (!resolved.provider.is_empty()).then_some(resolved.provider.as_str()),
                model: (!resolved.requested_model.is_empty())
                    .then_some(resolved.requested_model.as_str()),
                upstream_model: target.upstream_model(),
                provider_key_id: target.provider_key_id(),
                api_key_id: (!cancel_ctx.api_key_id.is_empty())
                    .then_some(cancel_ctx.api_key_id.as_str()),
                prompt_tokens: None,
                completion_tokens: None,
                total_tokens: None,
                request_id: &self.request_id,
                provider_request_id: None,
                served_by_model: None,
                routing_attempt_count: None,
                routing_fallback_count: None,
                error_kind: Some(CLIENT_DISCONNECTED_KIND),
                error: Some(phase.message()),
                mcp: None,
                cache: None,
                // Both filled when the request is finished below: the
                // request size if the body had been read before the caller
                // left, and no response size, since no head was written.
                request_body_bytes: None,
                response_body_bytes: None,
            };
            self.attribution.park_access_log(&line, None);
        }
        // The usage events the dropped handler never got to write
        // (AIBP-Cloud#1571) — and, on the body phase, the request's parked
        // access-log line, which goes out of the same chokepoint as the
        // terminal event so the two agree on the outcome. `Drop` runs
        // outside every scope, so the cell has to be installed for the call
        // or the chokepoint has nothing to take the line from.
        attribution::sync_scope(&self.attribution, || {
            cancel::emit(
                &self.state,
                self.endpoint,
                &self.request_id,
                &resolved,
                cancel_ctx,
                phase,
                self.trace.as_ref(),
            )
        });
        // Bound the labels the same way every other emit does: the model
        // through the configured set, the ProviderKey name off the row its
        // id names — a cancelled request must not be able to mint series
        // (#451), and its samples must land on the SAME label values the
        // request families use for the same target.
        let snap = self.state.snapshot.load();
        let model = if resolved.requested_model.is_empty() {
            std::borrow::Cow::Borrowed("unknown")
        } else {
            usage_attr::metric_model_label(&snap, &resolved.requested_model)
        };
        let resolved_pk = usage_attr::ResolvedPk::resolve(&snap, &resolved.provider_key_id);
        let pk = if resolved.provider_key_id.is_empty() {
            usage_attr::PkLabels::default()
        } else {
            resolved_pk.labels()
        };
        self.state.metrics.record_client_cancelled(CancelledLabels {
            endpoint: self.endpoint,
            model: model.as_ref(),
            provider_key_id: pk.id(),
            provider_key_name: pk.name(),
        });
    }
}

/// Per RFC 9110 §15.5.14, a request body that exceeds the gateway's
/// configured `request_body_limit_bytes` must surface as a clean
/// `413 Content Too Large` response — NOT an `ECONNRESET` from a
/// mid-write socket close. This middleware inspects the inbound
/// `Content-Length` header before any handler runs and short-circuits
/// with the OpenAI-shape error envelope when the declared size
/// exceeds the cap.
///
/// Bodies sent with chunked transfer encoding (no Content-Length)
/// fall through to handler-level body extraction, which still
/// enforces the limit but with the slower fail mode (the read errors
/// once the cap is hit). Catching the Content-Length-known case here
/// is the load-bearing user-visible win: the OpenAI Node SDK and
/// `fetch` both set Content-Length for non-streamed POSTs, and
/// without this middleware they see ECONNRESET (indistinguishable
/// from a network failure or a gateway crash) instead of 413.
///
/// Both short-circuits answer through [`crate::reject`], so a request
/// refused here still produces the access-log line and request metrics
/// every other terminal path emits — the handler it never reached can't
/// do it. The logged latency spans the body drain below, which is what
/// an oversize request actually costs the gateway.
async fn enforce_request_body_limit(
    State(state): State<ProxyState>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    let started = std::time::Instant::now();
    // /v1/messages must emit the Anthropic-shape error envelope
    // (closes #336). The middleware runs BEFORE the handler so the
    // handler's `into_anthropic_response()` would never see the
    // rejection — capture the inbound path here and use it to pick
    // the envelope shape on the reject paths below. Captured as
    // `bool` rather than holding a borrow into `request`, so the
    // `request.into_body()` move on the drain path doesn't conflict
    // with the captured value (audit HIGH-3 follow-up).
    //
    // Audit LOW-A (3rd audit): `/v1/messages/` (trailing slash) also
    // routes to the Anthropic handler via axum's path normalization,
    // but an exact-match check would miss it. The official Anthropic
    // SDK never appends a trailing slash so real-world exposure is
    // near-zero, but non-SDK callers (curl, custom clients) could
    // hit it. Accept both forms.
    let path = request.uri().path();
    let is_anthropic_path =
        path == "/v1/messages" || path == "/v1/messages/" || path == "/v1/messages/count_tokens";
    let envelope = if is_anthropic_path {
        reject::Envelope::Anthropic
    } else {
        reject::Envelope::OpenAi
    };
    // RFC 9110 §8.6 — a server SHOULD reject a request that carries
    // duplicate or conflicting `Content-Length` values rather than
    // act on the first one (which is a request-smuggling vector).
    let mut content_lengths = request
        .headers()
        .get_all(axum::http::header::CONTENT_LENGTH)
        .iter();
    // The access log takes the bounded route template, not the raw path.
    // This is the one logging site that runs before authentication AND
    // before route matching, so the raw path is unvalidated
    // caller-controlled text — the same reason the metric labels are
    // collapsed (#451).
    let endpoint = normalize_endpoint_label(path);
    let first = content_lengths.next();
    if content_lengths.next().is_some() {
        return reject::reject_before_dispatch(
            &state,
            request.method().as_str(),
            endpoint,
            &request_id_of(&request),
            None,
            started,
            envelope,
            ProxyError::InvalidRequest("conflicting Content-Length headers".into()),
        );
    }
    // `0` = the cap is disabled; the duplicate-Content-Length rejection
    // above still applies — that one is request-smuggling hygiene, not a
    // size limit.
    if let Some(declared) = first
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
    {
        if state.request_body_limit_bytes > 0 && declared > state.request_body_limit_bytes {
            // Capture what the logs need before the body move below
            // consumes the request.
            let method = request.method().clone();
            let request_id = request_id_of(&request);
            // Drain the inbound body so hyper can flush the 413 response
            // on the same HTTP/1.1 connection. Without this, hyper closes
            // the socket while the client is still writing, and the client
            // sees EPIPE/ECONNRESET instead of the 413.
            //
            // The refusal was decided before the body was read, so the line
            // reports no request size even though the drain reads it.
            attribution::note_request_body_discarded();
            let drain = drain_body(request.into_body()).await;
            record_body_limit_rejection(
                &state,
                endpoint,
                method.as_str(),
                &request_id,
                declared,
                &drain,
                started,
            );
            return reject::reject_before_dispatch(
                &state,
                method.as_str(),
                endpoint,
                &request_id,
                None,
                started,
                envelope,
                ProxyError::RequestTooLarge {
                    limit_bytes: state.request_body_limit_bytes,
                },
            );
        }
    }
    let (mut parts, body) = request.into_parts();
    let (body, account) = request_body_account::counted(body);
    parts.extensions.insert(account);
    next.run(Request::from_parts(parts, body)).await
}

/// The id `ensure_request_id` (the outermost layer) minted for this
/// request, so a rejection logged here joins the `x-aibp-request-id` the
/// caller was handed. The fallback only covers a router assembled without
/// that layer — every shipped path has it.
fn request_id_of(request: &Request<axum::body::Body>) -> String {
    request
        .extensions()
        .get::<request_id::RequestId>()
        .map(|r| r.0.clone())
        .unwrap_or_else(request_id::new_request_id)
}

/// How the drain of a refused body ended. A fixed vocabulary: it is both
/// a metric label and a log field, and `completed` vs the rest is what
/// tells an operator whether the caller could still read the 413.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrainOutcome {
    /// The caller finished sending. The connection is clean, so the 413
    /// reaches it.
    Completed,
    /// The byte cap was hit first. The rest of the body is never read, so
    /// the caller may see a reset instead of the 413.
    CapReached,
    /// The time budget expired with the caller still sending — same
    /// visible result as `CapReached`, different cause (a slow or
    /// dribbling client rather than a huge one).
    Timeout,
    /// The caller's stream errored mid-drain: it went away on its own.
    ClientReadError,
}

impl DrainOutcome {
    fn as_str(self) -> &'static str {
        match self {
            DrainOutcome::Completed => "completed",
            DrainOutcome::CapReached => "cap_reached",
            DrainOutcome::Timeout => "timeout",
            DrainOutcome::ClientReadError => "client_read_error",
        }
    }
}

/// What a drain cost and how it ended.
struct Drain {
    bytes: usize,
    outcome: DrainOutcome,
}

/// Read and discard the inbound body, bounded by both bytes and time.
///
/// Byte cap (32 MiB) prevents a huge `Content-Length` from consuming
/// unbounded memory.  Time cap (5 s) prevents a slowloris-style
/// client from holding the task indefinitely by dribbling data.
///
/// Returns how it ended, because those two bounds are exactly the cases
/// where the caller gets a connection reset instead of the 413 the drain
/// exists to deliver — and a discarded result made a reset caused here
/// indistinguishable from one caused anywhere else.
async fn drain_body(body: axum::body::Body) -> Drain {
    use http_body_util::BodyExt;

    const DRAIN_CAP: usize = 32 * 1024 * 1024;
    const DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

    let mut drained = 0usize;
    // Bound the future to its own statement: holding it in the `match`
    // scrutinee would keep `drained` mutably borrowed through the arms.
    let ended = tokio::time::timeout(DRAIN_TIMEOUT, async {
        let mut body = body;
        loop {
            match body.frame().await {
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        drained += data.len();
                        if drained >= DRAIN_CAP {
                            return DrainOutcome::CapReached;
                        }
                    }
                }
                // Distinguishing this from the clean end below is the
                // point: `while let Some(Ok(_))` folded a client that
                // vanished mid-body into "drained fine".
                Some(Err(_)) => return DrainOutcome::ClientReadError,
                None => return DrainOutcome::Completed,
            }
        }
    })
    .await;
    Drain {
        // On timeout the inner future is dropped mid-poll, so this is
        // what had been absorbed by then — the useful number.
        bytes: drained,
        outcome: ended.unwrap_or(DrainOutcome::Timeout),
    }
}

/// Emit the body-limit diagnostic for a refused request: what the caller
/// declared, what the cap was, how much of the body the gateway absorbed
/// and how that drain ended. Joined to the access log by `request_id`.
///
/// Level follows the outcome. A clean drain is routine and stays `info`;
/// a cap hit, a timeout or a mid-drain read error all mean the gateway
/// stopped reading while the caller was still writing — the case where
/// the caller sees a reset rather than the 413 — so those warn. The warn
/// is rate limited per outcome so a flood of oversize requests can't
/// amplify into a log flood; the counter above it is unconditional and
/// keeps the true volume regardless of what the limiter drops.
fn record_body_limit_rejection(
    state: &ProxyState,
    endpoint: &'static str,
    method: &str,
    request_id: &str,
    declared_content_length: usize,
    drain: &Drain,
    started: std::time::Instant,
) {
    let inbound_protocol = inbound_protocol_for_endpoint(endpoint);
    state
        .metrics
        .record_body_limit_rejection(endpoint, inbound_protocol, drain.outcome.as_str());

    let elapsed_ms = started.elapsed().as_millis() as u64;
    if drain.outcome == DrainOutcome::Completed {
        tracing::info!(
            target: "aibp::body_limit",
            request_id,
            endpoint,
            method,
            status = 413,
            declared_content_length,
            configured_limit_bytes = state.request_body_limit_bytes,
            drained_bytes = drain.bytes,
            drain_outcome = drain.outcome.as_str(),
            elapsed_ms,
            "request body exceeded the configured limit",
        );
    } else if warn_allowed(drain.outcome) {
        tracing::warn!(
            target: "aibp::body_limit",
            request_id,
            endpoint,
            method,
            status = 413,
            declared_content_length,
            configured_limit_bytes = state.request_body_limit_bytes,
            drained_bytes = drain.bytes,
            drain_outcome = drain.outcome.as_str(),
            elapsed_ms,
            "request body exceeded the configured limit and the drain did not finish",
        );
    }
}

/// At most one warn per abnormal outcome per second. Per outcome rather
/// than global so a steady stream of one kind can't mask the first of
/// another. Races between threads at the boundary can let a second line
/// through; that is cheaper than the synchronisation to prevent it, and
/// the counter is the source of truth for volume anyway.
fn warn_allowed(outcome: DrainOutcome) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};

    const WARN_INTERVAL_MS: u64 = 1_000;
    // `0` = never warned. Elapsed millis are clamped to >= 1 on store so
    // the sentinel can't collide with a warn in the first millisecond.
    static LAST_WARN_MS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static PROCESS_START: std::sync::LazyLock<std::time::Instant> =
        std::sync::LazyLock::new(std::time::Instant::now);

    let slot = match outcome {
        DrainOutcome::CapReached => 0,
        DrainOutcome::Timeout => 1,
        DrainOutcome::ClientReadError => 2,
        DrainOutcome::Completed => return false,
    };
    let now = (PROCESS_START.elapsed().as_millis() as u64).max(1);
    let last = LAST_WARN_MS[slot].load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < WARN_INTERVAL_MS {
        return false;
    }
    LAST_WARN_MS[slot].store(now, Ordering::Relaxed);
    true
}

/// Takes no [`ProxyState`]: liveness answers whether the process should
/// be restarted, and nothing about the gateway's state changes that
/// answer. See [`crate::health::livez_response`].
async fn livez(
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    crate::health::livez_response(params.contains_key("verbose"))
}

async fn readyz(
    State(state): State<ProxyState>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    let config_block = state
        .config_apply_age
        .as_ref()
        .and_then(|probe| crate::health::config_readiness_block(probe()));
    crate::health::readyz_response(&state.livez, config_block, params.contains_key("verbose"))
}

/// Inserts a guardrail together with the env-scoped attachment that puts it
/// in force.
///
/// A guardrail's scope is its attachments and nothing else — an unattached
/// guardrail governs nothing (AIBP-Cloud#1450 retired the fallback that
/// applied a zero-attachment guardrail to the whole environment). Tests that
/// want a guardrail to fire on the request under test go through here rather
/// than inserting into `snap.guardrails` alone; a test about scoping writes
/// the attachment it means instead.
#[cfg(test)]
pub(crate) fn seed_env_scoped_guardrail(
    snap: &aibp_core::AibpSnapshot,
    guardrail: aibp_core::ResourceEntry<aibp_core::Guardrail>,
) {
    let attachment: aibp_core::models::GuardrailAttachment = serde_json::from_str(&format!(
        r#"{{"guardrail_id": "{}", "scope_type": "env", "priority": 100}}"#,
        guardrail.id
    ))
    .expect("env attachment must parse");
    snap.guardrail_attachments
        .insert(aibp_core::ResourceEntry::new(
            format!("att-{}", guardrail.id),
            attachment,
            1,
        ));
    snap.guardrails.insert(guardrail);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_label_is_bounded_for_arbitrary_paths() {
        // Known routes pass through unchanged.
        assert_eq!(
            normalize_endpoint_label("/v1/chat/completions"),
            "/v1/chat/completions"
        );
        assert_eq!(normalize_endpoint_label("/v1/messages"), "/v1/messages");
        // Passthrough collapses regardless of provider/suffix — this is the
        // unbounded-cardinality vector from #451.
        assert_eq!(
            normalize_endpoint_label("/passthrough/openai/anything/unique-123"),
            "/passthrough_route"
        );
        assert_eq!(
            normalize_endpoint_label("/passthrough/openai/other-unique-456"),
            "/passthrough_route"
        );
        // Arbitrary unauthenticated paths bucket to a single label.
        assert_eq!(normalize_endpoint_label("/random/x"), "other");
        assert_eq!(normalize_endpoint_label("/random/y"), "other");
        // The scoped MCP endpoint collapses to one label regardless of the
        // server segment; the aggregated endpoint (with and without the
        // trailing slash) keeps its own — the exact `"/mcp/"` arm must stay
        // ahead of the `/mcp/` prefix arm.
        assert_eq!(normalize_endpoint_label("/mcp/alpha"), "/mcp/{server}");
        assert_eq!(normalize_endpoint_label("/mcp/unique-xyz"), "/mcp/{server}");
        assert_eq!(normalize_endpoint_label("/mcp"), "/mcp");
        assert_eq!(normalize_endpoint_label("/mcp/"), "/mcp");
    }

    use aibp_core::resource::ResourceEntry;
    use aibp_core::snapshot::SnapshotHandle;
    use aibp_core::{AibpSnapshot, ApiKey, Model, ProxyConfig};
    use aibp_gateway::{Hub, SseDecoder, SseEvent};
    use aibp_provider_openai::OpenAiBridge;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use futures::StreamExt;
    use reqwest::Client;
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn cfg() -> ProxyConfig {
        ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: 1_048_576,
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            // The cache tests below read `x-aibp-cache*` off the response.
            expose_debug_headers: true,
            tls: None,
            listeners: Vec::new(),
            thread_per_core: None,
            workers: None,
        }
    }

    fn openai_test_bridge() -> OpenAiBridge {
        let client = Client::builder()
            .user_agent("aibp-test/0.1")
            .no_proxy()
            .build()
            .unwrap();
        OpenAiBridge::with_client(client)
    }

    /// State used by the *existing* tests — cache disabled so the
    /// rate-limit / wiremock cases still see every request reach the
    /// upstream. Cache-specific tests build state with the default
    /// constructor (which keeps caching on) instead.
    fn build_state(snapshot: AibpSnapshot, hub: Arc<Hub>) -> ProxyState {
        let handle = SnapshotHandle::new(snapshot);
        ProxyState::new(handle, hub, &cfg()).without_cache()
    }

    fn build_state_with_cache(snapshot: AibpSnapshot, hub: Arc<Hub>) -> ProxyState {
        let handle = SnapshotHandle::new(snapshot);
        ProxyState::new(handle, hub, &cfg())
    }

    const PK_ID: &str = "11111111-1111-1111-1111-111111111111";

    fn model_entry(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "gpt-4o",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("model-id-1", model, 1)
    }

    fn provider_key_entry(api_base: &str) -> ResourceEntry<aibp_core::ProviderKey> {
        let cfg = format!(
            r#"{{"display_name":"openai-up","secret":"sk-upstream","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aibp_core::ProviderKey = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AibpSnapshot {
        let snap = AibpSnapshot::new();
        snap.provider_keys.insert(provider_key_entry(api_base));
        snap
    }

    /// An enabled inject-mode PassthroughRoute at `/passthrough/openai`,
    /// carrying the shared PK — the explicit-route successor of the
    /// removed implicit tunnel, so the ported #1116 semantics tests keep
    /// their original request shapes.
    fn passthrough_route_entry(target_url: &str) -> ResourceEntry<aibp_core::PassthroughRoute> {
        let cfg = format!(
            r#"{{
                "name": "openai-tunnel",
                "path_prefix": "/passthrough/openai",
                "target_url": "{target_url}",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let route: aibp_core::PassthroughRoute = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("route-id-1", route, 1)
    }

    fn apikey_entry(key: &str, allowed: &[&str]) -> ResourceEntry<ApiKey> {
        apikey_entry_with_limits(key, allowed, None)
    }

    fn apikey_entry_with_limits(
        key: &str,
        allowed: &[&str],
        rate_limit: Option<serde_json::Value>,
    ) -> ResourceEntry<ApiKey> {
        let allowed_json = serde_json::to_string(&allowed).unwrap();
        let rl_tail = match rate_limit {
            Some(v) => format!(", \"rate_limit\": {v}"),
            None => String::new(),
        };
        // Tests pass the plaintext bearer here (e.g. "sk-caller"); the
        // wire schema stores its SHA-256 (§9A.7B.4). Hash via the
        // canonical helper so request-side `Bearer <plaintext>` lookups
        // line up. `allowed_routes: ["*"]` keeps the passthrough-route
        // tests on the same shared key fixture (typed endpoints never
        // read it).
        let key_hash = ApiKey::hash_bearer(key);
        let cfg = format!(
            r#"{{"key_hash": "{key_hash}", "allowed_models": {allowed_json}, "allowed_routes": ["*"]{rl_tail}}}"#
        );
        let apikey: ApiKey = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("key-id-1", apikey, 1)
    }

    fn seed_snapshot(model: &str, allowed: &[&str], api_base: &str) -> AibpSnapshot {
        let snap = new_snap(api_base);
        snap.models.insert(model_entry(model));
        snap.apikeys.insert(apikey_entry("sk-caller", allowed));
        snap
    }

    /// Seed an env-scope keyword guardrail into a live snapshot handle.
    ///
    /// Uses `handle.rcu()` to atomically replace the snapshot and bump the
    /// version counter. `LiveGuardrailIndex` compares versions on every
    /// `resolve()` call; without the bump it would return a stale (empty)
    /// index regardless of when this helper is called relative to
    /// `build_state`. With the bump the index rebuilds on the next request,
    /// making the call-order invariant.
    ///
    /// `guardrail_json` must be a valid inline `Guardrail` JSON payload
    /// (same wire shape as `/aibp/<env>/guardrails/<uuid>`).
    /// A single env-scope attachment is inserted alongside it so the
    /// guardrail fires on every request.
    fn seed_guardrail(
        handle: &SnapshotHandle<AibpSnapshot>,
        guardrail_id: &str,
        guardrail_json: &str,
    ) {
        use aibp_core::models::{Guardrail as DomainGuardrail, GuardrailAttachment};
        let gid = guardrail_id.to_string();
        let row: DomainGuardrail = serde_json::from_str(guardrail_json).unwrap();
        let att: GuardrailAttachment = serde_json::from_str(&format!(
            r#"{{"guardrail_id": "{gid}", "scope_type": "env", "priority": 50}}"#
        ))
        .unwrap();
        // rcu: load current snapshot → clone it → insert guardrail entries →
        // store the new snapshot and bump the version. The closure is
        // idempotent: re-inserting the same id merely overwrites with
        // identical data, so retries under contention are safe.
        handle.rcu(|snap| {
            let new_snap = snap.clone();
            new_snap
                .guardrails
                .insert(ResourceEntry::new(gid.clone(), row.clone(), 1));
            new_snap.guardrail_attachments.insert(ResourceEntry::new(
                format!("att-{gid}"),
                att.clone(),
                1,
            ));
            new_snap
        });
    }

    /// Insert a default-enabled cache policy on the snapshot so the
    /// proxy's cache gate (chat::dispatch) opens the lookup path.
    /// Stage 2 honors existence + `enabled`; Stage 3 honors
    /// `applies_to`. The default `applies_to=all` (set by serde
    /// when omitted) matches every request, so existing tests that
    /// seed a bare policy keep passing.
    fn seed_cache_policy(snap: &AibpSnapshot, name: &str) {
        seed_cache_policy_with_applies_to(snap, name, "all");
    }

    /// Like `seed_cache_policy` but with a specific `applies_to`
    /// clause — used by the Stage 3 tests that pin the matcher's
    /// behaviour on `model:<name>` / `api_key:<id>`.
    fn seed_cache_policy_with_applies_to(snap: &AibpSnapshot, name: &str, applies_to: &str) {
        let cfg =
            format!(r#"{{"name": "{name}", "backend": "memory", "applies_to": "{applies_to}"}}"#,);
        let policy: aibp_core::models::CachePolicy = serde_json::from_str(&cfg).unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new(format!("cp-id-{name}"), policy, 1));
    }

    /// Disabled-policy seeder for #154 regression coverage. Posts a
    /// `CachePolicy{enabled: false, applies_to: "all"}` so the
    /// cache-gate predicate at chat.rs (`entry.value.enabled && ...`)
    /// must skip it.
    fn seed_cache_policy_disabled(snap: &AibpSnapshot, name: &str) {
        let cfg = format!(
            r#"{{"name": "{name}", "backend": "memory", "applies_to": "all", "enabled": false}}"#,
        );
        let policy: aibp_core::models::CachePolicy = serde_json::from_str(&cfg).unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new(format!("cp-id-{name}"), policy, 1));
    }

    /// Policy seeder with an explicit `backend` — used by the #519
    /// B.8 tests that pin per-policy backend dispatch.
    fn seed_cache_policy_with_backend(snap: &AibpSnapshot, name: &str, backend: &str) {
        let cfg = format!(r#"{{"name": "{name}", "backend": "{backend}", "applies_to": "all"}}"#);
        let policy: aibp_core::models::CachePolicy = serde_json::from_str(&cfg).unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new(format!("cp-id-{name}"), policy, 1));
    }

    fn seed_snapshot_with_limits(
        model: &str,
        allowed: &[&str],
        api_base: &str,
        rate_limit: serde_json::Value,
    ) -> AibpSnapshot {
        let snap = new_snap(api_base);
        snap.models.insert(model_entry(model));
        snap.apikeys.insert(apikey_entry_with_limits(
            "sk-caller",
            allowed,
            Some(rate_limit),
        ));
        snap
    }

    async fn run(app: Router, req: Request<Body>) -> axum::http::Response<Body> {
        app.oneshot(req).await.unwrap()
    }

    #[tokio::test]
    async fn non_streaming_happy_path_returns_openai_shaped_json() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-upstream",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["content"], "hi");
        assert_eq!(v["usage"]["total_tokens"], 3);
    }

    #[tokio::test]
    async fn missing_authorization_returns_401_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_api_key");
    }

    // ─── /mcp OAuth discovery surface (AIBP-Cloud#1143) ─────────────

    /// Activate the discovery surface on a snapshot: a valid
    /// mcp_auth_settings row plus one enabled trust provider.
    fn seed_oauth_discovery(snap: &AibpSnapshot) {
        let settings: aibp_core::models::McpAuthSettings =
            serde_json::from_str(r#"{"resource_url": "https://gw.example.com/mcp"}"#).unwrap();
        snap.mcp_auth_settings
            .insert(ResourceEntry::new("env-1", settings, 1));
        let provider: aibp_core::models::OidcProvider = serde_json::from_str(
            r#"{"name":"corp","issuer":"https://sso.example.com/realms/agents",
                "audiences":["https://gw.example.com/mcp"],
                "required_scopes":["mcp:tools"]}"#,
        )
        .unwrap();
        snap.oidc_providers
            .insert(ResourceEntry::new("op-1", provider, 1));
    }

    #[tokio::test]
    async fn prm_endpoints_serve_the_document_when_active() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        for path in [
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
        ] {
            let req = Request::builder()
                .method("GET")
                .uri(path)
                .body(Body::empty())
                .unwrap();
            let resp = run(app.clone(), req).await;
            assert_eq!(resp.status(), StatusCode::OK, "{path}");
            let bytes = to_bytes(resp.into_body(), 4096).await.unwrap();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v["resource"], "https://gw.example.com/mcp", "{path}");
            assert_eq!(
                v["authorization_servers"],
                serde_json::json!(["https://sso.example.com/realms/agents"]),
                "{path}"
            );
            assert_eq!(v["scopes_supported"], serde_json::json!(["mcp:tools"]));
        }
    }

    #[tokio::test]
    async fn prm_head_carries_the_get_headers_and_no_body() {
        // RFC 9110 §9.3.2. The routes are `any(...)`, so none of axum's
        // `get()` body stripping applies and the handler owns this.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        for path in [
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
        ] {
            let get = run(
                app.clone(),
                Request::builder()
                    .method("GET")
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            let get_length = get
                .headers()
                .get("content-length")
                .expect("GET reports a length")
                .clone();

            let head = run(
                app.clone(),
                Request::builder()
                    .method("HEAD")
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(head.status(), StatusCode::OK, "{path}");
            assert_eq!(
                head.headers().get("content-length"),
                Some(&get_length),
                "{path}: HEAD reports the length GET would send"
            );
            assert_eq!(
                head.headers().get("content-type").map(|v| v.as_bytes()),
                Some(&b"application/json"[..]),
                "{path}"
            );
            let body = to_bytes(head.into_body(), 4096).await.unwrap();
            assert!(body.is_empty(), "{path}: HEAD must send no content");
        }
    }

    #[tokio::test]
    async fn prm_endpoints_404_while_dormant() {
        let hub = Arc::new(Hub::new());
        // No mcp_auth_settings row: pre-#1143 state, byte-identical.
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        for path in [
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
        ] {
            // Every method — not just GET — must keep answering the bare
            // 404 the axum fallback produced before these routes existed.
            for method in ["GET", "POST", "PUT", "DELETE"] {
                let req = Request::builder()
                    .method(method)
                    .uri(path)
                    .body(Body::empty())
                    .unwrap();
                let resp = run(app.clone(), req).await;
                assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{method} {path}");
            }
        }
    }

    #[tokio::test]
    async fn prm_endpoints_reject_non_get_methods_when_active() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/.well-known/oauth-protected-resource")
            .body(Body::empty())
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(
            resp.headers().get("allow").and_then(|v| v.to_str().ok()),
            Some("GET, HEAD")
        );
    }

    #[tokio::test]
    async fn mcp_auth_failures_carry_the_challenge_when_active() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        // No credentials: bare resource_metadata.
        let req = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .unwrap();
        let resp = run(app.clone(), req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let challenge = resp
            .headers()
            .get("www-authenticate")
            .expect("401 on active /mcp must carry WWW-Authenticate")
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(
            challenge,
            "Bearer resource_metadata=\
             \"https://gw.example.com/.well-known/oauth-protected-resource/mcp\""
        );

        // A presented-but-unknown credential adds error="invalid_token".
        let req = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("authorization", "Bearer sk-wrong")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let challenge = resp
            .headers()
            .get("www-authenticate")
            .expect("rejected credential must carry WWW-Authenticate")
            .to_str()
            .unwrap()
            .to_string();
        assert!(challenge.contains("error=\"invalid_token\""), "{challenge}");
        assert!(challenge.contains("resource_metadata="), "{challenge}");
    }

    #[tokio::test]
    async fn mcp_401_has_no_challenge_while_dormant() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(
            resp.headers().get("www-authenticate").is_none(),
            "dormant /mcp must stay byte-identical to pre-#1143"
        );
    }

    #[tokio::test]
    async fn v1_auth_failures_never_carry_the_challenge() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(
            resp.headers().get("www-authenticate").is_none(),
            "the challenge is scoped to /mcp; /v1 is unchanged"
        );
    }

    #[tokio::test]
    async fn livez_reports_plain_ok_by_default() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("GET")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        assert_eq!(std::str::from_utf8(&bytes).unwrap(), "ok");
    }

    /// Every response — including success bodies, error envelopes, and
    /// short-circuited middleware rejections — must carry the gateway's
    /// `Server` product token (`AIBP/<version>`) so clients can identify
    /// the data plane without round-tripping to a status endpoint.
    #[tokio::test]
    async fn server_header_identifies_the_data_plane() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Success path — plain handler response.
        let ok_req = Request::builder()
            .method("GET")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();
        let ok_resp = run(app.clone(), ok_req).await;
        let ok_server = ok_resp
            .headers()
            .get(axum::http::header::SERVER)
            .expect("success response must carry Server header")
            .to_str()
            .unwrap()
            .to_string();
        assert!(
            ok_server.starts_with("AIBP/") && ok_server.len() > "AIBP/".len(),
            "expected `AIBP/<version>`, got {ok_server:?}"
        );

        // Error path — auth failure envelope. Same Server header must
        // appear so error responses don't accidentally hide the gateway's
        // identity (and don't leak any upstream Server token).
        let unauth_req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let unauth_resp = run(app, unauth_req).await;
        assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);
        let err_server = unauth_resp
            .headers()
            .get(axum::http::header::SERVER)
            .expect("error response must carry Server header")
            .to_str()
            .unwrap();
        assert_eq!(err_server, ok_server);
    }

    /// The 413 short-circuit runs INSIDE `SetResponseHeaderLayer` —
    /// `enforce_request_body_limit` rejects the request before any
    /// handler executes. This pins layer ordering: a regression that
    /// moves `SetResponseHeaderLayer` inside the body-limit middleware
    /// (or anywhere "below" it in the stack) would silently strip the
    /// Server header from 413 responses while every existing test
    /// still passed.
    #[tokio::test]
    async fn server_header_present_on_413_short_circuit() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let oversized = 2 * 1024 * 1024; // 2 MiB > 1 MiB cap from cfg()
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let server = resp
            .headers()
            .get(axum::http::header::SERVER)
            .expect("413 short-circuit must carry Server header")
            .to_str()
            .unwrap();
        assert!(
            server.starts_with("AIBP/"),
            "expected `AIBP/<version>`, got {server:?}"
        );
    }

    /// Security contract: the gateway must NEVER leak an upstream
    /// provider's `Server` token to the client. The passthrough handler
    /// copies upstream response headers wholesale (minus hop-by-hop),
    /// so an upstream like Cloudflare/nginx/gunicorn would surface its
    /// own Server unless `overriding` actually replaces it. A regression
    /// that swapped `overriding` → `if_not_present` would be a silent
    /// information-disclosure bug (provider fingerprinting via error
    /// envelopes) — this test locks the no-leak property.
    #[tokio::test]
    async fn server_header_overrides_upstream_provider_token_no_leak() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    // Upstream's identity — MUST NOT survive the round-trip.
                    .insert_header("server", "cloudflare-nginx/3.7-leakthis")
                    .set_body_json(serde_json::json!({
                        "id": "cmpl-upstream",
                        "model": "gpt-4o",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "x"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                    })),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Exactly one Server value — `overriding` replaces, doesn't append.
        let all: Vec<_> = resp
            .headers()
            .get_all(axum::http::header::SERVER)
            .iter()
            .collect();
        assert_eq!(
            all.len(),
            1,
            "exactly one Server value expected; got {all:?}"
        );

        let server = all[0].to_str().unwrap();
        assert!(
            server.starts_with("AIBP/"),
            "Server must be the gateway identity; got {server:?}"
        );
        assert!(
            !server.contains("cloudflare") && !server.contains("nginx"),
            "Upstream Server token leaked through; got {server:?}"
        );
    }

    #[tokio::test]
    async fn livez_rejects_non_get_requests() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    }

    #[tokio::test]
    async fn livez_stays_200_when_shutting_down() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub);
        state.livez.mark_shutting_down();
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "a draining process is healthy; failing liveness asks the platform \
             to restart it, which kills the requests the drain is finishing",
        );
    }

    #[tokio::test]
    async fn readyz_503s_when_the_config_probe_reports_no_apply_yet() {
        // Pins the config_apply_age plumbing through the router: a wired
        // probe reporting "no apply yet" must gate readiness with a 503.
        // Without this, dropping the probe wiring would leave readyz
        // reporting `[+]config ok` unconditionally (the field-None path),
        // byte-identical to wired-and-fresh — a silent downgrade of
        // readiness to shutdown-only that no other test would notice.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub).with_config_apply_age(Arc::new(|| None));
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/readyz?verbose")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.contains("[-]config failed: not ready"));
    }

    #[tokio::test]
    async fn readyz_stays_200_when_no_config_event_has_arrived_in_hours() {
        // A gateway whose environment is not changing receives no config
        // events, so the apply age grows without bound while the gateway is
        // perfectly healthy. Readiness must not read that as a fault: it
        // used to 503 past five minutes, which emptied the Kubernetes
        // Service of every replica once a deployment went idle.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub)
            .with_config_apply_age(Arc::new(|| Some(std::time::Duration::from_secs(7200))));
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/readyz?verbose")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.contains("[+]config ok"));
    }

    #[tokio::test]
    async fn health_route_is_not_found() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("GET")
            .uri("/health")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn unknown_api_key_returns_401() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-does-not-exist")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn model_not_in_allowed_list_returns_403() {
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        // ApiKey allows only "other-model", the caller asks for "my-gpt4".
        let snap = seed_snapshot("my-gpt4", &["other-model"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "permission_denied");
    }

    #[tokio::test]
    async fn unknown_model_returns_404_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["*"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"no-such-model","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "model_not_found");
    }

    #[tokio::test]
    async fn empty_messages_returns_400() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// Issue #324: missing required field on the chat-completion
    /// request body must surface as **400 Bad Request** per OpenAI's
    /// wire contract, not 422 Unprocessable Entity. SDKs branching
    /// on the status code see different semantics depending on
    /// which proxy they sit behind; a customer migrating between
    /// OpenAI direct and a gateway-fronted deployment needs the
    /// 400-vs-422 distinction to be wire-stable.
    ///
    /// Pre-fix: axum's `Json<ChatFormat>` extractor returned
    /// `JsonRejection::JsonDataError` → 422.
    /// Post-fix: the handler intercepts the JsonRejection and maps
    /// to `ProxyError::InvalidRequest` → 400.
    #[tokio::test]
    async fn missing_model_field_returns_400_not_422() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Valid JSON, valid `messages` field, but `model` omitted —
        // the OpenAI ChatCompletion contract requires it.
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "missing model field must surface as 400 per OpenAI wire contract — #324",
        );
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Companion case: missing `messages` field must also surface
    /// as 400. Same OpenAI wire contract — `messages` is required.
    #[tokio::test]
    async fn missing_messages_field_returns_400_not_422() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4"}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "missing messages field must surface as 400 per OpenAI wire contract — #324",
        );
        // Pin the envelope shape too — a future regression that
        // returned 400 with a non-OpenAI envelope (or empty body)
        // would otherwise pass on status alone. Per audit MEDIUM on
        // PR #400.
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Companion case: malformed JSON (syntax error) also must
    /// surface as 400, not 422. Same handler path as #324 — the
    /// JsonRejection variants for syntax vs data error both map
    /// to InvalidRequest.
    #[tokio::test]
    async fn malformed_json_returns_400() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{not even valid json"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "malformed JSON must surface as 400, not 422",
        );
        // Envelope-shape pin matching the sibling missing-field
        // tests — same JsonRejection → InvalidRequest path; the
        // envelope must stay OpenAI-shape on every variant.
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Issue #159: a request body whose declared `Content-Length`
    /// exceeds the configured cap must surface as `413 Content Too
    /// Large` per RFC 9110 §15.5.14, NOT as `ECONNRESET` from a
    /// mid-write socket close. Regression: the handler-level body
    /// extractor's overflow path was racing the client write,
    /// surfacing as a network failure indistinguishable from a
    /// gateway crash. The new middleware short-circuits on the
    /// declared size before any handler runs.
    #[tokio::test]
    async fn oversize_body_returns_413_envelope_with_content_length_check() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Declare a Content-Length well over the test cfg's 1 MiB cap
        // but ship a tiny actual body — the middleware MUST reject
        // based on the declared size alone, before reading the body.
        // (A real caller's `JSON.stringify` would set Content-Length
        // matching the body size; the assertion is "we trust the
        // declared header for the early reject".)
        let oversized = 2 * 1024 * 1024; // 2 MiB > 1 MiB cap
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        // OpenAI-shape envelope per docs/api-proxy.md §3:
        // `{ "error": { "message": ..., "type": "..." } }`
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("limit"),
            "413 message should reference the limit; got {message:?}"
        );
    }

    /// Audit HIGH-3 (#343): the body-limit middleware runs BEFORE
    /// the `/v1/messages` handler, so its rejection path must emit
    /// the Anthropic-shape envelope rather than the OpenAI-shape
    /// envelope — otherwise the Claude SDK's strict parser falls
    /// through to a generic exception. Same contract as the handler-
    /// side `into_anthropic_response()` for #336.
    #[tokio::test]
    async fn oversize_body_on_v1_messages_returns_anthropic_envelope_request_too_large() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let oversized = 2 * 1024 * 1024;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        // Anthropic-shape envelope per docs.anthropic.com/en/api/errors:
        // `{ "type": "error", "error": { "type": "...", "message": "..." } }`.
        assert_eq!(v["type"], "error", "Anthropic top-level discriminator");
        assert_eq!(
            v["error"]["type"], "request_too_large",
            "413 → Anthropic-canonical request_too_large per status-to-type mapping",
        );
        // OpenAI-only fields must be absent.
        assert!(v["error"].get("code").is_none());
        assert!(v["error"].get("param").is_none());
    }

    /// Audit MEDIUM-A (3rd audit) on #343: when the caller streams an
    /// oversize body without a declared Content-Length, the
    /// `enforce_request_body_limit` middleware skips its early reject
    /// (no length to compare), and the `Json<Value>` extractor's
    /// `DefaultBodyLimit` cap fires during read. That produces a
    /// `JsonRejection::BytesRejection`, which the handler MUST map
    /// to `RequestTooLarge` (413 + `error.type=="request_too_large"`)
    /// rather than `InvalidRequest` (400 + `"invalid_request_error"`)
    /// — the Claude SDK branches on `error.type=="request_too_large"`
    /// to mark requests as "non-retriable cap exceeded"; folding it
    /// into 400 breaks the retry-policy signal.
    #[tokio::test]
    async fn streaming_oversize_body_on_v1_messages_returns_413_request_too_large() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Build a streaming body that yields > 1 MiB chunk-by-chunk
        // with NO upstream-set Content-Length. The middleware can't
        // decide on size and will pass through; the per-extractor
        // `DefaultBodyLimit` cap (set to `request_body_limit_bytes`
        // in `build_router`) fires on the read, surfacing as
        // `JsonRejection::BytesRejection`.
        let chunk = vec![b'x'; 200 * 1024]; // 200 KiB per chunk
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let body = Body::from_stream(stream);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            // Intentionally NO Content-Length.
            .body(body)
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "streaming-oversize must surface as 413 request_too_large, NOT 400 invalid_request_error",
        );
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(
            v["error"]["type"], "request_too_large",
            "Anthropic-canonical 413 → request_too_large; mistakenly folding into invalid_request_error \
             breaks the Claude SDK's retry-policy branch",
        );
    }

    /// Audit LOW-A (3rd audit) on #343: the path-match guard in
    /// `enforce_request_body_limit` must accept both `/v1/messages`
    /// and `/v1/messages/` (trailing slash) — axum's path
    /// normalization routes both to the Anthropic handler, but a
    /// strict `==` check on the bare form would miss the trailing-
    /// slash variant. SDKs don't add the slash; non-SDK callers
    /// (curl, custom clients) might.
    #[tokio::test]
    async fn oversize_body_on_v1_messages_trailing_slash_still_anthropic_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let oversized = 2 * 1024 * 1024;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages/")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v["type"], "error",
            "trailing-slash /v1/messages/ must still emit Anthropic envelope",
        );
        assert_eq!(v["error"]["type"], "request_too_large");
    }

    /// Companion to the above: duplicate Content-Length on /v1/messages
    /// also emits Anthropic envelope. Smuggling-rejection path runs
    /// in the same middleware as the body-limit reject.
    #[tokio::test]
    async fn duplicate_content_length_on_v1_messages_returns_anthropic_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let body =
            r#"{"model":"my-gpt4","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#;
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len()),
        );
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len() + 1),
        );
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Issue #159 audit MEDIUM-3: duplicate `Content-Length` headers
    /// are a classic request-smuggling vector — a server that acts on
    /// the first value while a downstream peer acts on the second can
    /// be tricked into framing the body wrongly. Per RFC 9110 §8.6 a
    /// server SHOULD reject the request rather than disambiguate.
    #[tokio::test]
    async fn duplicate_content_length_headers_return_400_invalid_request() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let body = r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#;
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        // Inject TWO Content-Length headers (simulating a smuggling
        // attempt). axum's HeaderMap supports `append` for duplicate
        // names; the middleware must reject rather than read the
        // first value.
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len()),
        );
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len() + 1),
        );

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("Content-Length"),
            "smuggling-rejection message should mention Content-Length; got {message:?}"
        );
    }

    fn build_state_with_limit(snapshot: AibpSnapshot, hub: Arc<Hub>, limit: usize) -> ProxyState {
        let handle = SnapshotHandle::new(snapshot);
        let cfg = ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: limit,
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            expose_debug_headers: false,
            tls: None,
            listeners: Vec::new(),
            thread_per_core: None,
            workers: None,
        };
        ProxyState::new(handle, hub, &cfg).without_cache()
    }

    /// `request_body_limit_bytes: 0` (the default) disables the cap
    /// entirely. The load-bearing detail is axum's BUILT-IN 2 MiB
    /// `DefaultBodyLimit`: merely skipping our `max(limit)` layer would
    /// still reject bodies over 2 MiB with a stock rejection, so the
    /// router must install `DefaultBodyLimit::disable()`. A 2.5 MiB body
    /// — over axum's built-in cap — must reach the handler on both the
    /// declared-Content-Length path and the chunked path.
    #[tokio::test]
    async fn zero_limit_admits_bodies_over_axums_builtin_cap() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state_with_limit(snap, hub, 0));

        let filler = "x".repeat(2 * 1024 * 1024 + 512 * 1024); // 2.5 MiB
        let body =
            format!(r#"{{"model":"my-gpt4","messages":[{{"role":"user","content":"{filler}"}}]}}"#);

        // Declared Content-Length path (the middleware's early check).
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", body.len().to_string())
            .body(Body::from(body.clone()))
            .unwrap();
        let resp = run(app.clone(), req).await;
        assert_ne!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "limit 0 must not reject on declared size"
        );
        // The body parsed and dispatch ran (and failed on the unusable
        // upstream) — proving the request got PAST the extractor.
        assert!(
            resp.status().is_server_error(),
            "expected an upstream dispatch failure, got {}",
            resp.status()
        );

        // Chunked path (no Content-Length): this is the one axum's
        // built-in 2 MiB default would kill without `disable()`.
        let chunks: Vec<_> = body
            .into_bytes()
            .chunks(200 * 1024)
            .map(|c| c.to_vec())
            .collect();
        let stream = futures::stream::iter(chunks.into_iter().map(Ok::<_, std::io::Error>));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_ne!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "limit 0 must not cap a chunked body at axum's 2 MiB default"
        );
        assert!(resp.status().is_server_error());
    }

    /// A caller that sends everything it declared leaves the connection
    /// clean, so it can actually read the 413 the drain exists to
    /// deliver. This is the only outcome that is not a warning.
    #[tokio::test]
    async fn drain_reports_a_body_the_client_finished_sending() {
        let drain = drain_body(Body::from(vec![b'x'; 4096])).await;
        assert_eq!(drain.outcome, DrainOutcome::Completed);
        assert_eq!(drain.bytes, 4096);
    }

    /// Past the byte cap the rest of the body is never read, so the
    /// caller is likely to see a reset instead of the 413 — an operator
    /// has to be able to tell that apart from a clean drain.
    #[tokio::test]
    async fn drain_reports_hitting_the_byte_cap() {
        // One MiB over the 32 MiB cap, in chunks so nothing holds the
        // whole body at once.
        let chunk = vec![b'x'; 1024 * 1024];
        let stream =
            futures::stream::iter((0..33).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let drain = drain_body(Body::from_stream(stream)).await;
        assert_eq!(drain.outcome, DrainOutcome::CapReached);
        assert_eq!(drain.bytes, 32 * 1024 * 1024);
    }

    /// A client that dribbles (or stops) holds the drain until the time
    /// budget expires. `start_paused` advances the clock as soon as the
    /// runtime idles, so this costs no wall-clock time.
    #[tokio::test(start_paused = true)]
    async fn drain_reports_the_time_budget_expiring() {
        let head = futures::stream::iter([Ok::<_, std::io::Error>(vec![b'x'; 512])]);
        let never_ends = head.chain(futures::stream::pending());
        let drain = drain_body(Body::from_stream(never_ends)).await;
        assert_eq!(drain.outcome, DrainOutcome::Timeout);
        // What had been absorbed when the budget ran out, not zero.
        assert_eq!(drain.bytes, 512);
    }

    /// The client going away mid-body used to be folded into "drained
    /// fine" by a `while let Some(Ok(_))` loop, which is exactly the case
    /// an operator is trying to explain when a caller reports a reset.
    #[tokio::test]
    async fn drain_reports_the_client_vanishing_mid_body() {
        let stream = futures::stream::iter([
            Ok(vec![b'x'; 256]),
            Err(std::io::Error::other("connection reset")),
        ]);
        let drain = drain_body(Body::from_stream(stream)).await;
        assert_eq!(drain.outcome, DrainOutcome::ClientReadError);
        assert_eq!(drain.bytes, 256);
    }

    /// The rate limiter must never swallow the FIRST warning of a kind —
    /// that is the one an operator needs — and must not let one noisy
    /// outcome mask another's first occurrence.
    #[test]
    fn the_first_warning_of_each_abnormal_outcome_survives_the_rate_limit() {
        assert!(warn_allowed(DrainOutcome::Timeout));
        assert!(!warn_allowed(DrainOutcome::Timeout), "second within 1s");
        assert!(
            warn_allowed(DrainOutcome::ClientReadError),
            "a different outcome keeps its own budget"
        );
        assert!(
            !warn_allowed(DrainOutcome::Completed),
            "a clean drain is not a warning"
        );
    }

    /// A body-cap rejection short-circuits BEFORE any handler runs, and
    /// both the access log and the request metrics are emitted BY the
    /// handlers — so pre-fix a caller got a 413 the gateway kept no
    /// record of: nothing in the log, no `aibp_requests_total` sample.
    /// "Client reports 413, gateway shows nothing" was indistinguishable
    /// from the request never arriving.
    ///
    /// The metric is what this asserts, because it is per-`ProxyState`
    /// and so unaffected by whatever else the suite is doing; the log
    /// line — process-global tracing state, not safely assertable from a
    /// parallel unit test — is pinned end-to-end in the `body-edges` E2E.
    #[tokio::test]
    async fn body_cap_short_circuit_is_counted_like_any_other_terminal_path() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub); // 1 MiB cap from cfg()
        let app = build_router(state.clone());

        let oversized = 2 * 1024 * 1024;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let scrape = state.metrics.render();
        assert!(
            scrape.contains("aibp_requests_total") && scrape.contains(r#"status="413""#),
            "the 413 must be counted, got: {scrape}"
        );
    }

    /// The refusal is counted with the outcome of its drain, and both
    /// labels stay bounded: `endpoint` collapses to a route template even
    /// when the caller invents the path. This surface answers before
    /// authentication, so an unbounded label here would let anyone mint
    /// series at will (#451).
    #[tokio::test]
    async fn body_cap_rejection_is_counted_with_a_bounded_endpoint_and_its_outcome() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub); // 1 MiB cap from cfg()
        let app = build_router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/caller-invented-path-9d3f")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", (2 * 1024 * 1024).to_string())
            .body(Body::from("{}"))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let scrape = state.metrics.render();
        let sample = scrape
            .lines()
            .find(|l| l.starts_with("aibp_proxy_request_body_limit_rejections_total{"))
            .unwrap_or_else(|| panic!("the refusal must be counted, got: {scrape}"));
        assert!(
            sample.contains(r#"endpoint="/passthrough_route""#),
            "the caller's path must not reach the label: {sample}"
        );
        assert!(sample.contains(r#"outcome="completed""#), "{sample}");
        // A relayed API is not the gateway's own OpenAI surface, and the
        // usage event already tags these rows `passthrough` — the two must
        // not put one request on different protocols.
        assert!(
            sample.contains(r#"inbound_protocol="passthrough""#),
            "{sample}"
        );
    }

    /// The chunked path reaches the handler, which rejects at its body
    /// extractor and returns before the dispatch tail — silent for the
    /// same reason, one layer further in. Locks the handler-side half.
    #[tokio::test]
    async fn chunked_oversize_rejection_is_counted_like_any_other_terminal_path() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub);
        let app = build_router(state.clone());

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let scrape = state.metrics.render();
        assert!(
            scrape.contains(r#"status="413""#),
            "the 413 must be counted, got: {scrape}"
        );
    }

    /// The duplicate-Content-Length rejection is smuggling hygiene, not
    /// a size limit — it must keep firing when the cap is disabled.
    #[tokio::test]
    async fn zero_limit_still_rejects_duplicate_content_length() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state_with_limit(snap, hub, 0));

        let body = r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#;
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len()),
        );
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len() + 1),
        );
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// Chunked oversize on a handler that used to take a bare
    /// `Json<Value>` extractor: the rejection must be the OpenAI
    /// envelope, not axum's stock `text/plain` 413. (The
    /// Content-Length path was already correct via the middleware;
    /// the chunked path leaked the stock rejection.)
    #[tokio::test]
    async fn chunked_oversize_on_v1_completions_returns_openai_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .expect("413 must carry the JSON envelope, not axum's text/plain rejection");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Same contract for the raw-`Bytes` handlers (batches /
    /// fine-tuning).
    #[tokio::test]
    async fn chunked_oversize_on_v1_batches_returns_openai_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/batches")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .expect("413 must carry the JSON envelope, not axum's text/plain rejection");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Chunked oversize multipart upload: axum's `MultipartError`
    /// classifies the cap hit as 413, and the handlers must preserve
    /// that instead of folding every multipart error into 400.
    #[tokio::test]
    async fn chunked_oversize_multipart_returns_413_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let boundary = "aibp-test-boundary-413";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend(vec![b'x'; 2 * 1024 * 1024]); // over the 1 MiB test cap
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let chunks: Vec<_> = body.chunks(200 * 1024).map(|c| c.to_vec()).collect();
        let stream = futures::stream::iter(chunks.into_iter().map(Ok::<_, std::io::Error>));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("limit"),
            "413 message should reference the limit; got {message:?}"
        );
    }

    /// The passthrough tunnel reads its body manually (`to_bytes`), so
    /// the `0` sentinel has to be widened there too — this is the site
    /// the first audit round caught unconverted, where every POST got
    /// `413 request body exceeds 0-byte limit` on the new default.
    #[tokio::test]
    async fn zero_limit_passthrough_post_is_not_rejected() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        snap.passthrough_routes
            .insert(passthrough_route_entry("http://unused"));
        let app = build_router(build_state_with_limit(snap, hub, 0));

        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"gpt-4o","input":"hi"}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_ne!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "limit 0 must not reject the passthrough body"
        );
        // Past the body read; the dispatch then failed on the unusable
        // upstream.
        assert!(
            resp.status().is_server_error(),
            "expected an upstream dispatch failure, got {}",
            resp.status()
        );
    }

    /// With a configured cap, a chunked over-limit passthrough body is
    /// a 413 in the envelope — and a transport fault stays a 400, no
    /// longer mislabelled as `RequestTooLarge`.
    #[tokio::test]
    async fn chunked_oversize_on_passthrough_returns_openai_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        snap.passthrough_routes
            .insert(passthrough_route_entry("http://unused"));
        let app = build_router(build_state(snap, hub));

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&bytes).expect("413 must carry the JSON envelope");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("limit"),
            "413 message should reference the limit; got {message:?}"
        );
    }

    /// Issue #159 companion: a body within the cap must NOT be
    /// rejected — the middleware short-circuits ONLY when the
    /// Content-Length exceeds the cap, leaving normal traffic
    /// untouched. Without this guard, a regression that always-
    /// rejected (e.g. comparing the wrong field) would be invisible
    /// since most existing tests don't set Content-Length.
    #[tokio::test]
    async fn within_limit_body_is_not_rejected_by_middleware() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-ok",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let body = r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", body.len().to_string())
            .body(Body::from(body))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn upstream_429_passes_through_with_openai_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_string("rate limited"))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "upstream_error");
    }

    /// Issues #322 + #327: when an OpenAI upstream returns a coded
    /// 4xx with the standard `{error:{message,type,code,param}}`
    /// envelope, the gateway:
    /// - preserves `message`, `code`, and `param` verbatim so SDK
    ///   retry logic that branches on `error.code` keeps working;
    /// - normalises `error.type` to the DP-stable token
    ///   `"upstream_error"`, hiding the upstream's private taxonomy
    ///   from the customer (the upstream `type` here —
    ///   `"upstream_test_fixture"` — is mock-llm's internal label
    ///   and must not bleed through).
    #[tokio::test]
    async fn upstream_openai_4xx_forwards_code_and_param_but_normalises_type_per_issue_327() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_raw(
                br#"{"error":{"message":"upstream forced 429","type":"upstream_test_fixture","code":"forced_429","param":"model"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let bytes = to_bytes(resp.into_body(), 2048).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["message"], "upstream forced 429");
        // Per #327: `error.type` is the DP-stable taxonomy, NOT the
        // upstream's `type`. The upstream's `upstream_test_fixture`
        // token must NOT leak to the customer envelope.
        assert_eq!(v["error"]["type"], "upstream_error");
        // Per #322: `error.code` and `error.param` ARE preserved so
        // SDK retry logic can branch on the granular code.
        assert_eq!(v["error"]["code"], "forced_429");
        assert_eq!(v["error"]["param"], "model");
    }

    /// Issue #322 fallback contract: when the upstream body is not a
    /// recognisable JSON envelope (HTML error page, garbled text), the
    /// gateway must NOT crash or surface raw bytes; it falls back to
    /// the generic `upstream_error` envelope with the truncated body
    /// as `message`. This pins the content-type guard.
    #[tokio::test]
    async fn upstream_4xx_non_json_body_falls_back_to_generic_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                b"<html><body>403 Forbidden by WAF</body></html>".as_slice(),
                "text/html",
            ))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 2048).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        // Generic envelope: type=upstream_error, message contains the
        // truncated raw body (no JSON parse attempted on text/html).
        assert_eq!(v["error"]["type"], "upstream_error");
        assert!(v["error"].get("code").is_none() || v["error"]["code"].is_null());
    }

    /// Issue #322 sanity check on the 5xx branch: upstream 5xx still
    /// collapses to 502 with the generic envelope, carrying the
    /// upstream's own `error.message`.
    #[tokio::test]
    async fn upstream_openai_5xx_with_json_envelope_collapses_and_keeps_the_message() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_raw(
                br#"{"error":{"message":"engine offline shard 47","type":"server_error","code":"engine_overloaded"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let bytes = to_bytes(resp.into_body(), 2048).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "upstream_error");
        assert_eq!(v["error"]["message"], "engine offline shard 47");
        // Upstream `code` (engine_overloaded) must also not pass
        // through on 5xx.
        assert!(
            v["error"].get("code").is_none() || v["error"]["code"].is_null(),
            "upstream 5xx `error.code` must not pass through; got code={:?}",
            v["error"]["code"]
        );
    }

    /// Cross-provider contract: Anthropic upstream 5xx → client sees an
    /// OpenAI-shape envelope `{error:{type:"upstream_error",...}}` with
    /// status 502 (collapsed per `BridgeError::http_status`, see
    /// crates/aibp-gateway/src/bridge.rs).
    #[tokio::test]
    async fn upstream_anthropic_5xx_collapses_to_502_with_openai_envelope() {
        use aibp_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(503).set_body_string(
                r#"{"type":"error","error":{"type":"overloaded_error","message":"upstream busy"}}"#,
            ))
            .mount(&upstream)
            .await;

        let snap = AibpSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        // Anthropic-shape leaks must not bleed through to the client.
        assert_eq!(v["error"]["type"], "upstream_error");
        assert!(v["error"]["message"].is_string());
    }

    /// Cross-provider 4xx forwarding (issue #327): Anthropic upstream
    /// 400 reaches the OpenAI-client side with `error.type` normalised
    /// to the DP-stable `"upstream_error"` token — Anthropic's private
    /// taxonomy (`invalid_request_error`, `authentication_error`, etc.)
    /// must not bleed through.
    #[tokio::test]
    async fn upstream_anthropic_400_normalises_type_to_upstream_error() {
        use aibp_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                br#"{"type":"error","error":{"type":"invalid_request_error","message":"bad input"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let snap = AibpSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "upstream_error");
        assert_eq!(v["error"]["message"], "bad input");
        // Anthropic `invalid_request_error` doesn't derive an OpenAI
        // string code — translation table emits `code: null`.
        assert!(v["error"].get("code").is_none() || v["error"]["code"].is_null());
    }

    /// Issue #322 + #327 cross-wire contract: Anthropic upstream
    /// `rate_limit_error` must derive OpenAI `error.code =
    /// rate_limit_exceeded` (so SDK retry logic that switches on
    /// `error.code` recognises the rate-limit failure regardless of
    /// upstream), while `error.type` stays as the DP-stable
    /// `"upstream_error"` (per #327, Anthropic's `rate_limit_error`
    /// token must not bleed through).
    #[tokio::test]
    async fn upstream_anthropic_rate_limit_derives_openai_rate_limit_exceeded_code() {
        use aibp_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(429).set_body_raw(
                br#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let snap = AibpSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        // Per #327: `error.type` is the DP-stable token, never the
        // upstream's. Per #322: `error.code` is the derived OpenAI
        // string code so SDK retry logic fires correctly.
        assert_eq!(v["error"]["type"], "upstream_error");
        assert_eq!(v["error"]["code"], "rate_limit_exceeded");
        assert_eq!(v["error"]["message"], "slow down");
    }

    /// Garbage upstream body (200 + non-JSON) must surface as 502 with
    /// `error.type = "upstream_decode_error"` — distinct from the 4xx/5xx
    /// `upstream_error` token so dashboards can tell parsing failures
    /// apart from upstream errors.
    #[tokio::test]
    async fn upstream_unparseable_body_returns_502_decode_error_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string("{not valid json"))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "upstream_decode_error");
    }

    #[tokio::test]
    async fn provider_without_registered_bridge_returns_503() {
        // Snapshot has a Model targeting openai, but the Hub is empty.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
