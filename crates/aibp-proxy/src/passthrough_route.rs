//! Explicit passthrough routes (`PassthroughRoute` resources).
//!
//! Replaces the removed implicit `/passthrough/:provider/*rest` tunnel: a
//! route binds a gateway entry (path prefix and/or inbound `Host`) to ONE
//! upstream target with its own gateway-auth mode and credential handling.
//! There is no implicit provider→Model credential borrowing
//! (AIBP-Cloud#1127) and no forced `Authorization` replacement
//! (AIBP-Cloud#1312).
//!
//! ## Envelope detection
//!
//! The request body's envelope is detected once per exchange from its
//! top-level keys ([`detect_protocol`]), with the `messages` envelope split
//! into OpenAI Chat and Anthropic Messages by the request path or the
//! `anthropic-version` header ([`refine_request_protocol`]). It drives
//! guardrail text extraction, content capture and usage extraction for both
//! the request and the response (buffered or streamed). Detection never
//! affects the relay itself — bodies are forwarded verbatim regardless —
//! and every extraction degrades to the whole lossy-UTF-8 body when the
//! detected shape yields no text, so a mis-detected envelope loses no audit
//! coverage. SSE upstream responses are always relayed incrementally;
//! anything else is buffered (guardrails and usage need the whole body).
//!
//! Two further request shapes are recognised among bodies that carry no
//! LLM envelope ([`detect_raw_usage_shape`]): a Cohere-style rerank
//! (`query` + a `documents` array) and the DashScope native service
//! envelope (`model` + an `input` object). They stay opaque for guardrails,
//! capture and streams; only their `model` and a unary JSON response's
//! token counts are read.
//!
//! ## What a detected envelope observes
//!
//! Usage is read by the TYPED endpoint's own parser for the protocol the
//! exchange is metered as ([`Metering`]): the envelope above, refined by the
//! request path for embeddings and image surfaces, whose bodies carry
//! another envelope's key — and for a buffered reply, the envelope the
//! response itself names first. Every counter then carries that protocol's
//! accounting; a report its parser cannot read records nothing, as on the
//! typed endpoint. A shape no typed endpoint serves gets a per-shape adapter
//! that states its own (see [`PassthroughUsage`]). An exchange metered as a
//! protocol a typed endpoint serves counts once in the LLM request tier and
//! records the `aibp_llm_*` token families as that endpoint does, and like
//! it the caller's model alias, TTFT, and a 499 for a stream the client
//! abandoned; anything else stays proxy-only.
//!
//! Guardrail text and capture are deliberately WIDER than the typed
//! endpoints' scans: the relay forwards every field of the body, so the
//! scan reads every decoded string value and leaves out only the slots
//! known to be opaque (media, signatures, ids), rather than parsing the
//! body into the typed request and scanning the fields it models.
//!
//! ## Entry points
//!
//! - [`entry`] — the proxy router's **fallback** handler. Path-prefix
//!   routes match here, after every typed route has had its chance, so a
//!   route can never shadow `/v1/*`, `/mcp`, or `/a2a`. A no-match request
//!   keeps the pre-existing plain 404, `/passthrough/*` included — that
//!   namespace is claimed by explicit routes like any other.
//! - [`host_dispatch`] — a **pre-routing** middleware (after URL rewriting in
//!   `build_router`). A request whose `Host` matches an enabled route's
//!   `hosts` was never addressed to this gateway's own API, so it must not
//!   fall into a typed route that happens to share the path (forward-proxy
//!   traffic: a TLS-terminating device delivers e.g.
//!   `Host: api.githubcopilot.com` with its original path). On a host
//!   match the middleware dispatches straight to [`entry`].
//!
//! ## Auth
//!
//! Per-route `auth_mode`: `gateway_key` reads the standard
//! `Authorization: Bearer` / `x-api-key` gateway credential; `header_key`
//! reads it from the route's `auth_header_name` (leaving `Authorization`
//! for the upstream credential); `anonymous` binds the request to the
//! route's `anonymous_key_id` principal, gated by `source_cidrs`. Every
//! mode ends in an [`AuthenticatedKey`] whose `allowed_routes` ACL, rate
//! limits, and budget apply unchanged.
//!
//! ## Credentials
//!
//! `inject` strips inbound credential headers (the ProviderKey's
//! `strip_headers`) and injects the configured ProviderKey's secret with
//! the per-provider auth shape (#166). `forward_client` forwards the
//! caller's own credential headers verbatim and strips only the gateway's
//! side-channel headers, so the gateway credential never leaks upstream.

use std::sync::Arc;
use std::time::{Duration, Instant};

use aibp_obs::AccessLog;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use percent_encoding::percent_decode;
use url::Url;

use aibp_core::resource::ResourceEntry;
use aibp_core::{PassthroughAuthMode, PassthroughCredentialMode, PassthroughRoute};

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;
use crate::host::inbound_host;
use crate::state::ProxyState;

/// Bounded `model` metric label for passthrough-route requests. Route
/// traffic resolves no Model; per-route attribution lives on the usage
/// event (`passthrough_route_name`), not in Prometheus label space.
const PASSTHROUGH_MODEL_LABEL: &str = "passthrough";

/// `provider` metric label for `forward_client` routes, which have no
/// ProviderKey to take a provider name from.
const BYO_PROVIDER_LABEL: &str = "byo";

/// Endpoint label for metrics/usage attribution: one family for all
/// passthrough-route traffic (route names are operator data, not label
/// space).
const ENDPOINT_LABEL: &str = "/passthrough_route";

/// Cap on the recorded `client_identity` value (an operator-injected
/// header, but the value itself arrives from the wire).
const IDENTITY_VALUE_CAP: usize = 256;

/// Headers ALWAYS stripped before forwarding upstream, regardless of route
/// configuration: HTTP protocol metadata the outbound client recomputes,
/// plus RFC 7230 §6.1 hop-by-hop headers.
const ALWAYS_STRIP: &[&str] = &[
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "traceparent",
    // W3C trace context (AIBP-Cloud#1279): stripped unconditionally, same
    // as the standard pipeline's never-forward set — the caller's trace
    // ids are not the provider's to see, and passthrough forwarded them
    // verbatim before this entry existed. A future provider-side
    // propagation opt-in would inject the gateway's own context instead.
    "tracestate",
    "transfer-encoding",
    "upgrade",
    // Gateway-owned correlation id: the dispatch sets its own value, and
    // `RequestBuilder::header` appends — an inbound copy would reach the
    // upstream as a duplicate.
    "x-aibp-request-id",
];

// ---------------------------------------------------------------------------
// Routing entry points
// ---------------------------------------------------------------------------

/// `true` when any enabled route's `hosts` matches the request's inbound
/// host. The cheap pre-routing probe [`host_dispatch`] uses to decide
/// whether the request belongs to a foreign-host route at all.
fn has_host_match(snapshot: &aibp_core::AibpSnapshot, host: Option<&str>) -> bool {
    let Some(host) = host else { return false };
    snapshot
        .passthrough_routes
        .entries()
        .iter()
        .any(|e| e.value.enabled && e.value.matches_host(host))
}

/// Pre-routing middleware: dispatch foreign-host traffic to the entry
/// stack before the typed router can match on the path. See the module
/// doc. The dispatch target is a layered router carrying the same shared
/// per-request layers as the main stack (body limits, in-flight/cancel
/// telemetry, the Server-header override) — calling the bare handler here
/// would silently exempt foreign-host traffic from all of them.
pub async fn host_dispatch(
    State((state, entry_stack)): State<(ProxyState, axum::Router)>,
    req: Request,
    next: Next,
) -> Response {
    let snapshot = state.snapshot.load();
    let matched = has_host_match(&snapshot, inbound_host(&req).as_deref());
    drop(snapshot);
    if matched {
        use tower::ServiceExt;
        return match entry_stack.oneshot(req).await {
            Ok(resp) => resp,
            // `Router`'s service error is `Infallible`.
            Err(never) => match never {},
        };
    }
    next.run(req).await
}

/// One matched route plus how it matched (what the target path remainder
/// is).
struct MatchedRoute {
    entry: Arc<ResourceEntry<PassthroughRoute>>,
    /// The request path with the route's `path_prefix` stripped when the
    /// match used one; the full path for host-only matches. Empty or
    /// `/`-leading.
    remainder: String,
    /// Whether the route's `path_prefix` was STRIPPED from the path (a
    /// `target_url` mount). Enables the `/v1` dedup, which only makes
    /// sense when an operator-written prefix joins an operator-written
    /// target — never for a `preserve_host` mirror of the caller's URL.
    prefix_matched: bool,
    /// The inbound host, when one was present. Needed for
    /// `preserve_host` targets.
    host: Option<String>,
}

/// `true` when `path` sits under `prefix` on a segment boundary:
/// `/copilot` matches `/copilot` and `/copilot/x`, never `/copilotx`.
fn path_under_prefix(path: &str, prefix: &str) -> bool {
    match path.strip_prefix(prefix) {
        Some(rest) => rest.is_empty() || rest.starts_with('/'),
        None => false,
    }
}

/// Select the route serving `(host, path)`, or `None`.
///
/// A route matches when every dimension it configures matches (`hosts`,
/// `path_prefix`, or both). The most specific match wins: host-matched
/// routes beat path-only ones, longer path prefixes beat shorter, and a
/// residual tie picks the smallest resource id so replicas agree.
fn match_route(
    snapshot: &aibp_core::AibpSnapshot,
    host: Option<&str>,
    path: &str,
) -> Option<MatchedRoute> {
    let mut best: Option<(bool, usize, Arc<ResourceEntry<PassthroughRoute>>)> = None;
    for e in snapshot.passthrough_routes.entries() {
        let r = &e.value;
        if !r.enabled {
            continue;
        }
        let host_matched = match &r.hosts {
            Some(_) => match host {
                Some(h) => r.matches_host(h),
                None => false,
            },
            None => false,
        };
        if r.hosts.is_some() && !host_matched {
            continue;
        }
        let prefix_len = match &r.path_prefix {
            Some(p) => {
                if !path_under_prefix(path, p) {
                    continue;
                }
                p.len()
            }
            None => 0,
        };
        if r.hosts.is_none() && r.path_prefix.is_none() {
            // Schema-unreachable, but never let such a row match everything.
            continue;
        }
        let candidate = (host_matched, prefix_len, Arc::clone(&e));
        best = Some(match best.take() {
            None => candidate,
            Some(cur) => {
                let cur_rank = (cur.0, cur.1);
                let cand_rank = (candidate.0, candidate.1);
                match cand_rank.cmp(&cur_rank) {
                    std::cmp::Ordering::Greater => candidate,
                    std::cmp::Ordering::Equal if candidate.2.id < cur.2.id => candidate,
                    _ => cur,
                }
            }
        });
    }
    best.map(|(_, prefix_len, entry)| {
        // A `preserve_host` route mirrors an upstream that owns its own
        // path space (the forward-proxy shape): the prefix is a MATCH
        // condition there, not a mount point, so the path is relayed whole.
        // Stripping is for `target_url` routes, where the prefix is the
        // gateway-side mount and the remainder joins the target's base.
        let prefix_matched = prefix_len > 0 && !entry.value.preserve_host;
        let remainder = if prefix_matched {
            path[prefix_len..].to_string()
        } else {
            path.to_string()
        };
        MatchedRoute {
            entry,
            remainder,
            prefix_matched,
            host: host.map(str::to_string),
        }
    })
}

/// Router fallback + host-dispatch target. Resolves the route, runs the
/// pipeline, and owns the request-level telemetry for both outcomes.
pub async fn entry(
    State(state): State<ProxyState>,
    mut client: crate::client_ip::ClientContext,
    req: Request,
) -> Response {
    let started = Instant::now();
    let snapshot = state.snapshot.load();
    let host = inbound_host(&req);
    let path = req.uri().path().to_string();

    let method = req.method().clone();
    let request_id = client.request_id.clone();

    let Some(matched) = match_route(&snapshot, host.as_deref(), &path) else {
        // Every unmatched path, `/passthrough/*` included, takes the
        // router's ordinary miss path: the namespace is entirely the
        // operator's to claim with explicit `passthrough_route` resources.
        crate::reject::emit_unrouted_access_log(
            method.as_str(),
            &path,
            &request_id,
            None,
            StatusCode::NOT_FOUND.as_u16(),
            started,
        );
        return StatusCode::NOT_FOUND.into_response();
    };

    let route_name = matched.entry.value.name.clone();
    // The route is this family's attribution — it names no model — so the
    // cancel guard needs it to file a row for a caller that hangs up while
    // the upstream is still thinking (AIBP-Cloud#1571).
    crate::attribution::note_passthrough_route(&route_name);
    // The route names its own credential slot (`auth_header_name`), which
    // no exporter list may capture: it carries the caller's gateway key.
    if let Some(slot) = matched.entry.value.auth_header_name.as_deref() {
        if client
            .request_headers
            .remove(&slot.to_ascii_lowercase())
            .is_some()
        {
            crate::attribution::note_request_headers(&client.request_headers);
        }
    }

    // Filled inside `dispatch` at chain resolution, so the failure branch
    // — where an input-guardrail block lands — stamps the enforced hits
    // too (AIBP-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    match dispatch(
        &state, &snapshot, &matched, req, &client, started, &mut audit,
    )
    .await
    {
        Ok(resp) => resp,
        Err(RouteError { error, auth }) => {
            let status = error.status().as_u16();
            let elapsed = started.elapsed();
            let api_key_id = auth.as_deref().unwrap_or("");
            let (error_kind, error_message) = crate::attempt::access_log_error(&error);
            emit_access_log(
                &method,
                &path,
                &route_name,
                api_key_id,
                status,
                elapsed,
                elapsed,
                &request_id,
                None,
                Some((error_kind, error_message.as_str())),
            );
            crate::request_metrics::record(
                &state,
                ENDPOINT_LABEL,
                crate::request_metrics::Caller::unattributed(auth.as_deref()),
                crate::request_metrics::Upstream {
                    provider: BYO_PROVIDER_LABEL,
                    model: PASSTHROUGH_MODEL_LABEL,
                    ..Default::default()
                },
                status,
                elapsed,
            );
            let mut event = crate::usage_attr::build_error_usage_event(
                "passthrough",
                &request_id,
                "",
                api_key_id,
                status,
                crate::usage_attr::EventError::of(&error),
                error.is_guardrail_block(),
                &client,
                crate::usage_attr::applied_guardrails(&audit),
                crate::usage_attr::enforced_hits(&audit),
                crate::usage_attr::guardrail_scores(&audit),
                crate::usage_attr::bypass_reason(&audit),
            );
            // The route matched before the pipeline failed, so a rejected
            // request still attributes to it — an operator triaging 401s
            // per route needs the name on the event, not just in the log.
            event.passthrough_route_name = route_name.clone();
            let usage_model =
                crate::usage_attr::usage_event_model_label(&snapshot, &event.requested_model);
            crate::usage_attr::emit_prepared_usage_event(
                &state,
                &snapshot,
                crate::operation::PASSTHROUGH,
                event.clone(),
                crate::usage_attr::usage_event_labels(
                    &usage_model,
                    &crate::usage_attr::ResolvedPk::unresolved(),
                ),
                client.trace.as_ref(),
            );
            error.into_response()
        }
    }
}

/// Pipeline error plus whatever caller identity was established before it
/// fired, so the error-path telemetry can still attribute the request.
struct RouteError {
    error: ProxyError,
    auth: Option<String>,
}

impl RouteError {
    fn pre_auth(error: ProxyError) -> Self {
        Self { error, auth: None }
    }
    fn of(error: ProxyError, auth: &AuthenticatedKey) -> Self {
        Self {
            error,
            auth: Some(auth.entry.id.clone()),
        }
    }
}

/// `true` only for the SSE media type itself. Parameters are permitted, but a
/// prefix such as `text/event-streaming` is an ordinary buffered response and
/// must remain subject to the normal output-guardrail path.
fn response_is_sse(headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(header::CONTENT_TYPE).iter();
    let Some(value) = values.next() else {
        return false;
    };
    values.next().is_none()
        && value.to_str().ok().is_some_and(|value| {
            value.split(';').next().is_some_and(|media_type| {
                media_type.trim().eq_ignore_ascii_case("text/event-stream")
            })
        })
}

/// A raw-relay client must never hand encoded success bytes to an output
/// selector. `identity` is harmless; every other (or malformed) coding is
/// unavailable for inspection unless the upstream honored our identity-only
/// request negotiation.
fn response_has_non_identity_content_encoding(headers: &HeaderMap) -> bool {
    headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .any(|value| {
            let Ok(value) = value.to_str() else {
                return true;
            };
            let mut saw_coding = false;
            for coding in value.split(',') {
                let coding = coding.trim();
                if coding.is_empty() || !coding.eq_ignore_ascii_case("identity") {
                    return true;
                }
                saw_coding = true;
            }
            !saw_coding
        })
}

// ---------------------------------------------------------------------------
// The pipeline
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    matched: &MatchedRoute,
    req: Request,
    client: &crate::client_ip::ClientContext,
    started: Instant,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
) -> Result<Response, RouteError> {
    let route = &matched.entry.value;
    let route_id: &str = &matched.entry.id;

    // Route-level source allowlist. For `anonymous` it is the only gate in
    // front of the bound principal; for the other modes optional hardening.
    if !source_allowed(route, &client.source_ip) {
        tracing::warn!(
            route = %route.name,
            source_ip = %client.source_ip,
            "request rejected: client IP not in passthrough route source_cidrs"
        );
        return Err(RouteError::pre_auth(ProxyError::RouteIpRestricted(
            route.name.clone(),
        )));
    }

    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let query = req.uri().query().map(str::to_string);
    let incoming_headers = req.headers().clone();

    // Gateway authentication per the route's mode. Every mode ends in a
    // real AuthenticatedKey so ACL / rate limits / budget / attribution
    // downstream need no per-mode branches.
    let auth = authenticate(
        state,
        snapshot,
        route,
        &incoming_headers,
        client,
        &method,
        &path,
    )
    .await
    .map_err(RouteError::pre_auth)?;

    // Route ACL: explicit grant, mirroring allowed_agents.
    if !auth.key().can_access_route(&route.name) {
        return Err(RouteError::of(
            ProxyError::RouteForbidden(route.name.clone()),
            &auth,
        ));
    }

    // Resolve the upstream credential source before spending work on the
    // body: a misconfigured route should fail fast and identically on
    // every request.
    let pk_entry = match route.credential_mode {
        PassthroughCredentialMode::Inject => {
            let id = route.provider_key_id.as_deref().unwrap_or_default();
            let entry = snapshot.provider_keys.get_by_id(id).ok_or_else(|| {
                RouteError::of(
                    ProxyError::InvalidRequest(format!(
                        "passthrough route {:?} references an unknown provider key",
                        route.name
                    )),
                    &auth,
                )
            })?;
            if entry.value.api_key.is_empty() {
                return Err(RouteError::of(
                    ProxyError::InvalidRequest(format!(
                        "passthrough route {:?} provider_key has empty api_key",
                        route.name
                    )),
                    &auth,
                ));
            }
            Some(entry)
        }
        PassthroughCredentialMode::ForwardClient => None,
    };

    let base = if route.preserve_host {
        // `preserve_host` is only schema-legal with a `hosts` allowlist,
        // and only host-matched requests reach a hosts-bearing route — so
        // the derived target is bounded by the operator's own list.
        let host = matched.host.as_deref().ok_or_else(|| {
            RouteError::of(
                ProxyError::InvalidRequest(format!(
                    "passthrough route {:?} preserves the host but the request carries none",
                    route.name
                )),
                &auth,
            )
        })?;
        format!("https://{host}")
    } else {
        route
            .target_url
            .as_deref()
            .unwrap_or_default()
            .trim_end_matches('/')
            .to_string()
    };

    // Build the target URL from the matched remainder. The `/v1` dedup
    // (#164) only applies when an operator-written prefix joins an
    // operator-written target; a host-matched full path is the real
    // client's own URL and is never rewritten.
    let rest_raw = matched.remainder.trim_start_matches('/');
    let rest = if matched.prefix_matched {
        strip_redundant_version_segment(&base, rest_raw)
    } else {
        rest_raw
    };
    let url =
        join_target_url(&base, rest, query.as_deref()).map_err(|e| RouteError::of(e, &auth))?;

    // End-user identity injected by the upstream device, captured before
    // the strip pass and recorded on the usage event.
    let client_identity = route
        .identity_header
        .as_deref()
        .and_then(|h| incoming_headers.get(h))
        .and_then(|v| v.to_str().ok())
        .map(|v| {
            v.chars()
                .filter(|c| !c.is_control())
                .take(IDENTITY_VALUE_CAP)
                .collect::<String>()
        })
        .unwrap_or_default();

    // Buffer the request body under the configured cap (guardrails and
    // the protocol probe need the whole thing; the tunnel forwards it
    // verbatim).
    let body_limit = state.request_body_limit_bytes;
    let body_bytes: Bytes =
        axum::body::to_bytes(req.into_body(), crate::error::body_read_cap(body_limit))
            .await
            .map_err(|err| {
                RouteError::of(
                    if crate::error::is_length_limit_error(&err) {
                        ProxyError::RequestTooLarge {
                            limit_bytes: body_limit,
                        }
                    } else {
                        ProxyError::InvalidRequest("failed to read request body".into())
                    },
                    &auth,
                )
            })?;

    // Guardrail chain for this route (+ the caller's key/team/env scopes).
    let guardrail_ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: route_id,
        model_id: "",
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.guardrail_index.resolve(&guardrail_ctx);
    *audit_out = resolved_chain.audit_log();
    let mut monitor_hits: Vec<aibp_core::GuardrailMonitorHit> = Vec::new();
    let output_guardrail_active = aibp_guardrails::Guardrail::runs_on_output(&resolved_chain);

    // Envelope detection: once per exchange, from the request body's
    // top-level keys; the response and stream frames reuse it. Keep a
    // malformed JSON-like root distinct from an ordinary opaque body: a
    // failed selector must never silently become a whole-body raw scan.
    let (protocol, probe_error) = match probe_json(&body_bytes) {
        JsonProbe::Raw => (PassthroughProtocol::Raw, None),
        JsonProbe::Protocol(protocol) => (protocol, None),
        JsonProbe::Unevaluable(error) => (PassthroughProtocol::Raw, Some(error)),
    };
    let protocol = refine_request_protocol(protocol, &path, &incoming_headers);
    let raw_shape = detect_raw_usage_shape(protocol, &body_bytes);
    let metering = metering_protocol(protocol, raw_shape, &path);

    // INPUT guardrails on the (envelope-extracted) request text.
    if !resolved_chain.is_empty() {
        let request_text =
            probe_error.map_or_else(|| try_request_guardrail_text(protocol, &body_bytes), Err);
        let text = match request_text {
            Ok(text) => Some(text),
            Err(err) if !err.is_unevaluable() => {
                Some(request_guardrail_text(protocol, &body_bytes))
            }
            Err(err)
                if !aibp_guardrails::Guardrail::refuses_unevaluable_input(&resolved_chain) =>
            {
                tracing::debug!(
                    guardrail_hook = "input",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route request text; resolved chain does not fail closed",
                );
                resolved_chain.record_unevaluable_input_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                None
            }
            Err(err) => {
                tracing::warn!(
                    guardrail_hook = "input",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route request text; blocking",
                );
                return Err(RouteError::of(
                    crate::error::guardrail_block_error(
                        "request",
                        None,
                        Some(crate::error::TAG_UNSCANNABLE_BODY),
                    ),
                    &auth,
                ));
            }
        };
        if let Some(text) = text {
            let chat = aibp_gateway::ChatFormat::new(
                route.name.clone(),
                vec![aibp_gateway::ChatMessage::user(text)],
            );
            let (verdict, hits) = aibp_guardrails::Guardrail::check_input_unmaskable_observed(
                &resolved_chain,
                &chat,
            )
            .await;
            monitor_hits.extend(hits);
            if let aibp_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                // Per #153 the matched-pattern detail stays in ops logs only.
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "input",
                    route = %route.name,
                    reason = %reason,
                    "guardrail blocked passthrough-route request",
                );
                return Err(RouteError::of(
                    crate::error::guardrail_block_error(
                        "request",
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    ),
                    &auth,
                ));
            }
        }
    }

    // Content capture (exporter-gated): the request body text, in the same
    // exporter-only channel the typed endpoints use. Captured after the
    // input guardrail so a blocked request records nothing.
    let content_cap = aibp_obs::content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );
    // The whole request body, as the typed endpoints capture it — they
    // serialize the parsed request, not the text they extracted from it.
    // Structure matters to an audit (roles, tool definitions, parameters),
    // and the capture truncator is JSON-aware, so it reduces the body
    // rather than cutting it mid-token.
    let captured_prompt = content_cap.map(|_| String::from_utf8_lossy(&body_bytes).into_owned());

    // The alias the caller addressed, for the usage event's attribution.
    let requested_model = body_model_name(protocol, raw_shape, &body_bytes);

    // Rate limits AFTER the input guardrail so a content block doesn't burn
    // an RPM slot (matching the typed endpoints). The body's `model` field
    // reserves a configured Model's own layers only for `inject` routes,
    // scoped to the ProviderKey's provider — the #805 contract, minus the
    // credential borrowing. `forward_client` upstreams are not configured
    // Models, so a same-named model of some provider must never match.
    let model_rl = pk_entry
        .as_ref()
        .map(|pk| pk.value.provider.to_ascii_lowercase())
        .filter(|prov| !prov.is_empty())
        .and_then(|prov| body_model_rate_limit(snapshot, &prov, &body_bytes));
    let reservation = crate::quota::enforce(state, snapshot, &auth, model_rl.as_ref())
        .await
        .map_err(|e| RouteError::of(e, &auth))?;
    // The injected credential's own budget, after the key's: when both are
    // exhausted the key's is the more specific answer.
    if let Some(pk) = pk_entry.as_ref() {
        crate::budget::gate(state, snapshot)
            .check_provider_key(&pk.id)
            .map_err(|e| RouteError::of(e, &auth))?;
    }

    // ----- outbound request -----

    let conn = pk_entry
        .as_ref()
        .and_then(|pk| pk.value.upstream_connection());
    // A passthrough route promises provider response bytes verbatim. Use the
    // no-decode client even for buffered responses: otherwise reqwest can
    // transparently inflate a non-success SSE body while stripping its
    // representation headers before `stream_opaque_response` relays it.
    let http_client = crate::http_client::raw_relay_client_for(conn.as_ref());

    // Strip set: protocol metadata always; per-mode credential handling.
    let mut strip: std::collections::HashSet<String> =
        ALWAYS_STRIP.iter().map(|s| (*s).to_string()).collect();
    if let Some(h) = route.identity_header.as_deref() {
        strip.insert(h.to_ascii_lowercase());
    }
    match route.credential_mode {
        PassthroughCredentialMode::Inject => {
            // The ProviderKey's configurable strip list (defaults:
            // authorization, cookie, set-cookie, x-api-key — #411).
            if let Some(pk) = pk_entry.as_ref() {
                strip.extend(
                    pk.value
                        .strip_headers
                        .iter()
                        .map(|s| s.to_ascii_lowercase()),
                );
            }
            // The two slots the injection below writes are stripped
            // UNCONDITIONALLY — `RequestBuilder::header` appends, so a
            // `strip_headers` override that keeps `authorization` would
            // put the caller's credential on the wire beside the injected
            // one. Explicit client-credential forwarding is what
            // `forward_client` is for; inject never double-sends.
            strip.insert("authorization".into());
            strip.insert("x-api-key".into());
            // The header-key slot never goes upstream either.
            if let Some(h) = route.auth_header_name.as_deref() {
                strip.insert(h.to_ascii_lowercase());
            }
        }
        PassthroughCredentialMode::ForwardClient => {
            // BYO: forward the caller's credentials, strip exactly the
            // headers the GATEWAY consumed, so its own credential never
            // leaks upstream.
            match route.auth_mode {
                // A caller that sent the gateway key in its dedicated
                // header left `authorization` / `x-api-key` for the
                // upstream; that header itself never leaves
                // (`header_forward_blocked`).
                PassthroughAuthMode::GatewayKey
                    if crate::auth::admitted_via_gateway_key_header(&incoming_headers) => {}
                PassthroughAuthMode::GatewayKey => {
                    strip.insert("authorization".into());
                    strip.insert("x-api-key".into());
                }
                PassthroughAuthMode::HeaderKey => {
                    if let Some(h) = route.auth_header_name.as_deref() {
                        strip.insert(h.to_ascii_lowercase());
                    }
                }
                PassthroughAuthMode::Anonymous => {}
            }
        }
    }

    // A route forwards the caller's headers by default, so the operator's
    // `forward_client_headers` is an OVERRIDE of the strip set above: the
    // names it admits ride upstream even though this route would otherwise
    // have removed them. That is what puts the caller's own credential on
    // an internal upstream that authorizes on it — in `gateway_key` mode
    // `authorization` is exactly the header the gateway just consumed to
    // identify this caller, and the strip set would otherwise take it.
    //
    // `header_forward_blocked` still holds: `host`, the hop-by-hop
    // headers, and the gateway's own namespace break the exchange rather
    // than changing who it comes from, so no pattern reaches them. And
    // `content-length` on top of it, which the standard pipeline gets from
    // its second tier: reqwest derives the outbound length from the body
    // it is handed, but hyper honours a caller-set value verbatim instead,
    // so a relayed copy is a request-framing bug waiting for the first
    // body this route rewrites.
    //
    // The exact-name rule is per ROUTE here. `/v1/*` and MCP read the
    // caller's credential out of `authorization` or `x-api-key`, both on
    // the shared list, but a route names its own slots: under `auth_mode:
    // header_key` the gateway credential arrives in `auth_header_name`,
    // and `identity_header` is one the route promises to strip. Neither
    // can be a name the shared list already covers in any way that helps:
    // the route schema rejects most of them outright, and the two it
    // permits are on that list anyway. So without this a `["x-*"]`
    // pattern would relay the very header this gateway authenticated the
    // caller with. Naming either in full still forwards it — the rule is
    // unchanged, only its input.
    //
    // A fixed array rather than a collected `Vec`: there are at most two,
    // on a per-request path. An unset slot stands as `""`, which matches
    // nothing — a header name is never empty, on the wire or in the
    // schema, so the empty entry needs no filtering out.
    let route_slots = [
        route.auth_header_name.as_deref().unwrap_or_default(),
        route.identity_header.as_deref().unwrap_or_default(),
    ];
    let forwards = |name: &str| {
        aibp_core::forward_pattern_admits_with(&route.forward_client_headers, name, &route_slots)
            && !aibp_core::header_forward_blocked(name)
            && name != "content-length"
    };

    let mut builder = http_client.request(method.clone(), &url);
    // Which slots the caller's own headers are taking, so the injection
    // below leaves them alone. Resolved from what the caller ACTUALLY
    // sent, not from the configuration: an operator who opts a slot in
    // must not blank the gateway's credential for every caller who happens
    // to send nothing there.
    let mut forwarded_slots: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (name, value) in &incoming_headers {
        let lower = name.as_str().to_ascii_lowercase();
        // Asked of EVERY inbound header, not only the ones the strip set
        // named: `x-aibp-*` is the gateway's own namespace, and only
        // `x-aibp-request-id` was ever in `ALWAYS_STRIP`, so a caller's
        // `x-aibp-routing-tags` used to ride upstream and forge a
        // gateway assertion there. Nothing an operator writes overrides
        // this, which is what the field's own description promises.
        if aibp_core::header_forward_blocked(&lower) {
            continue;
        }
        // The raw relay disables reqwest decompression to preserve an
        // upstream's non-success SSE bytes. When output guardrails need to
        // inspect successful replies, negotiate an inspectable response
        // rather than forwarding a client request for a compressed one.
        if output_guardrail_active && lower == "accept-encoding" {
            continue;
        }
        if strip.contains(&lower) {
            if !forwards(&lower) {
                continue;
            }
            forwarded_slots.insert(lower);
        }
        builder = builder.header(name, value);
    }

    if output_guardrail_active {
        builder = builder.header(header::ACCEPT_ENCODING, "identity");
    }

    // Inject the gateway-held upstream credential (inject mode only).
    // Strip ran first, so this never adds a second value to a slot the
    // caller's own header already took (#411 ordering). That is a
    // statement about the INJECTION, not about the wire: a caller who
    // repeated the slot still has every value relayed below, which is
    // what `forward_client_headers` promises on this surface.
    if let Some(pk) = pk_entry.as_ref() {
        let api_key = pk.value.api_key.as_str();
        let provider_lower = pk.value.provider.to_ascii_lowercase();
        if provider_lower == "anthropic" {
            // Anthropic's documented auth shape (#166): `x-api-key` +
            // `anthropic-version`, never a redundant Bearer alongside.
            if !forwarded_slots.contains("x-api-key") {
                builder = builder.header("x-api-key", api_key);
            }
            // Only when the caller sent none. `RequestBuilder::header`
            // appends, and `anthropic-version` is in no strip set — every
            // Anthropic SDK sends its own, so injecting unconditionally
            // put two revisions on the wire and let the upstream pick.
            // A route relays the body verbatim and decodes nothing, so
            // the caller's revision is the right one to keep.
            if !incoming_headers.contains_key("anthropic-version") {
                builder = builder.header("anthropic-version", "2023-06-01");
            }
        } else if !forwarded_slots.contains("authorization") {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {api_key}"));
        }
    }

    builder = builder.header("x-aibp-request-id", &client.request_id);

    if !body_bytes.is_empty() {
        builder = builder.body(body_bytes.clone());
    }

    // Exchange bound. The timeout (route override, else the gateway
    // default) must not bound the relay itself — a healthy long-lived SSE
    // stream is the point — but a blackholed upstream still can't pin the
    // connection: the header phase (and, below, a non-SSE body read) get
    // the bound via an explicit timer.
    let exchange_timeout = route
        .timeout_ms
        .map(Duration::from_millis)
        .or(state.default_timeouts.request);
    // A healthy SSE relay can be arbitrarily long, but no single silence
    // gap may keep its concurrency reservation forever. Route-level timeout
    // is the most specific bound; otherwise mirror the deployment stream →
    // request fallback used by typed streaming routes.
    let stream_read_timeout = route
        .timeout_ms
        .map(Duration::from_millis)
        .or(state.default_timeouts.stream)
        .or(state.default_timeouts.request);

    let bridge_timeout = |d: Duration| aibp_gateway::BridgeError::Timeout {
        elapsed_ms: d.as_millis().min(u64::MAX as u128) as u64,
        cause: "passthrough route upstream exchange".into(),
    };
    // The attempt begins here. `upstream_latency_ms` / `upstream_ttft_ms`
    // are attempt-scoped by contract, so they must not count the gateway's
    // own pre-dispatch work (auth, guardrail scan, rate-limit reservation)
    // — that belongs to `downstream_latency_ms`, which runs from `started`.
    let attempt_started = Instant::now();
    crate::attribution::note_upstream_wait_begin();
    let send_fut = builder.send();
    let sent = match exchange_timeout {
        Some(d) => match tokio::time::timeout(d, send_fut).await {
            Ok(r) => r,
            Err(_) => {
                crate::attribution::note_upstream_wait_end(false);
                return Err(RouteError::of(ProxyError::Bridge(bridge_timeout(d)), &auth));
            }
        },
        None => send_fut.await,
    };
    if sent.is_err() {
        crate::attribution::note_upstream_wait_end(false);
    }
    let upstream_resp = sent.map_err(|e| {
        RouteError::of(
            ProxyError::Bridge(crate::dispatch::reqwest_error_to_bridge(&e, started)),
            &auth,
        )
    })?;

    let status = upstream_resp.status();
    let resp_headers = upstream_resp.headers().clone();
    aibp_gateway::note_upstream_response(&resp_headers);
    // Explicit `text/event-stream` only. Deliberately STRICTER than
    // `dispatch::upstream_body_is_sse`, which the typed relays use: a
    // passthrough route carries arbitrary REST traffic where most responses
    // are not SSE, so an unknown content type buffers — the arm that scans
    // — here, while on a relay that has just asked an LLM to stream the
    // same guess would 502 an upstream that merely mislabels itself. Not
    // drift: see that function's doc comment for why the two populations
    // take opposite defaults.
    let is_sse = response_is_sse(&resp_headers);
    let success_response_is_encoded = status.is_success()
        && output_guardrail_active
        && response_has_non_identity_content_encoding(&resp_headers);
    let bypass_uninspectable_output = success_response_is_encoded
        && !aibp_guardrails::Guardrail::refuses_unevaluable_output(&resolved_chain);

    let mut telemetry = RouteTelemetry {
        state: state.clone(),
        route_name: route.name.clone(),
        trace: client.trace.clone(),
        provider_label: pk_entry
            .as_ref()
            .map(|pk| pk.value.provider.to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| BYO_PROVIDER_LABEL.to_string()),
        pk_id: pk_entry
            .as_ref()
            .map(|pk| pk.id.to_string())
            .unwrap_or_default(),
        method: method.clone(),
        path: path.clone(),
        request_id: client.request_id.clone(),
        api_key_id: auth.entry.id.clone(),
        caller: auth.caller(),
        jwt: auth.jwt.clone(),
        anonymous: auth.anonymous,
        client_identity,
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.clone(),
        request_headers: client.request_headers.clone(),
        started,
        attempt_started,
        status: status.as_u16(),
        usage: None,
        labelled_usage: None,
        service_tier: None,
        requested_model,
        metering,
        upstream_ttft_ms: 0,
        downstream_first_ms: None,
        stream_reached_end: false,
        streaming: false,
        error_class: String::new(),
        error_message: String::new(),
        failure_status: None,
        monitor_hits,
        audit: audit_out.clone(),
        captured_prompt,
        content_cap: content_cap.map(|c| c as usize),
        response_text: String::new(),
        guardrail_blocked: false,
        emitted: false,
    };

    // The raw relay keeps error representations untouched, including their
    // `Content-Encoding` and byte length. A successful reply that ignores
    // our identity-only negotiation cannot be parsed safely by either the
    // buffered or SSE output selector, so refuse it before any compressed
    // bytes can become a guardrail input. A configured fail-open output
    // policy still forwards the original representation and records the
    // bypass; fail-closed keeps the refusal contract.
    if success_response_is_encoded {
        if bypass_uninspectable_output {
            tracing::debug!(
                guardrail_hook = "output",
                route = %route.name,
                "cannot inspect an encoded successful passthrough-route response; resolved chain does not fail closed",
            );
            resolved_chain.record_unevaluable_output_bypass(crate::error::TAG_UNSCANNABLE_BODY);
        } else {
            tracing::warn!(
                guardrail_hook = "output",
                route = %route.name,
                "cannot inspect an encoded successful passthrough-route response; blocking",
            );
            telemetry.guardrail_blocked = true;
            telemetry.emitted = true;
            return Err(RouteError::of(
                crate::error::guardrail_block_error(
                    "response",
                    None,
                    Some(crate::error::TAG_UNSCANNABLE_BODY),
                ),
                &auth,
            ));
        }
    }

    if is_sse {
        telemetry.streaming = true;
        let stream_hold = reservation.into_stream_hold();
        // Non-success replies, and encoded fail-open success replies, are
        // opaque relay contracts. They must remain byte-for-byte data: no
        // output guardrail, heartbeat, or SSE parsing may rewrite them.
        if !status.is_success() || bypass_uninspectable_output {
            return Ok(stream_opaque_response(
                upstream_resp,
                resp_headers,
                status,
                telemetry,
                &client.request_id,
                stream_hold,
                stream_read_timeout,
            ));
        }
        return Ok(stream_response(
            protocol,
            resolved_chain,
            upstream_resp,
            resp_headers,
            status,
            telemetry,
            &client.request_id,
            stream_hold,
            stream_read_timeout,
        ));
    }

    // ----- buffered response -----

    // A non-SSE answer: the reqwest request carries no built-in timeout,
    // so the body read gets the exchange bound explicitly (same blackhole
    // guard as the send).
    let body_fut = upstream_resp.bytes();
    let read = match exchange_timeout {
        Some(d) => match tokio::time::timeout(d, body_fut).await {
            Ok(r) => r,
            Err(_) => {
                telemetry.emitted = true;
                return Err(RouteError::of(ProxyError::Bridge(bridge_timeout(d)), &auth));
            }
        },
        None => body_fut.await,
    };
    crate::attribution::note_upstream_wait_end(read.is_ok());
    let resp_body = read.map_err(|e| {
        telemetry.emitted = true;
        RouteError::of(
            ProxyError::Bridge(aibp_gateway::BridgeError::UpstreamDecode(e.to_string())),
            &auth,
        )
    })?;

    // Output guardrails govern generated successful answers. A provider's
    // non-success body is its error contract, so preserve its status, headers,
    // and bytes instead of replacing a 4xx/5xx with a local guardrail 422.
    // A 2xx body that reports a failure in-band is the provider's error,
    // relayed as sent like a non-success one, and recorded as a failure.
    let in_band = if status.is_success() {
        body_in_band_error(protocol, &resp_body)
    } else {
        None
    };
    if let Some(err) = &in_band {
        telemetry.record_failure(err);
    }
    if status.is_success() && !bypass_uninspectable_output && output_guardrail_active {
        let text = match try_buffered_response_guardrail_text(protocol, &resp_body) {
            Ok(text) => Some(text),
            // An error body with no answer in it is the provider's failure,
            // not an answer the guardrail could not read. One that carries
            // answer text beside its error is still scanned.
            Err(_) if in_band.is_some() => None,
            Err(err)
                if !aibp_guardrails::Guardrail::refuses_unevaluable_output(&resolved_chain) =>
            {
                tracing::debug!(
                    guardrail_hook = "output",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route response text; resolved chain does not fail closed",
                );
                resolved_chain.record_unevaluable_output_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                None
            }
            Err(err) => {
                tracing::warn!(
                    guardrail_hook = "output",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route response text; blocking",
                );
                telemetry.guardrail_blocked = true;
                telemetry.emitted = true;
                return Err(RouteError::of(
                    crate::error::guardrail_block_error(
                        "response",
                        None,
                        Some(crate::error::TAG_UNSCANNABLE_BODY),
                    ),
                    &auth,
                ));
            }
        };
        if let Some(text) = text {
            let synth = aibp_gateway::ChatResponse {
                logprobs: None,
                more_choices: Vec::new(),
                id: String::new(),
                model: route.name.clone(),
                message: aibp_gateway::ChatMessage::assistant(text),
                finish_reason: aibp_gateway::FinishReason::Stop,
                usage: aibp_gateway::UsageStats::default(),
                service_tier: None,
            };
            let (verdict, hits) = aibp_guardrails::Guardrail::check_output_unmaskable_observed(
                &resolved_chain,
                &synth,
            )
            .await;
            telemetry.monitor_hits.extend(hits);
            if let aibp_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    route = %route.name,
                    reason = %reason,
                    "guardrail blocked passthrough-route response",
                );
                telemetry.guardrail_blocked = true;
                // The telemetry guard has not emitted yet; drop it silently and
                // let the shared error path report the 422.
                telemetry.emitted = true;
                return Err(RouteError::of(
                    crate::error::guardrail_block_error(
                        "response",
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    ),
                    &auth,
                ));
            }
        }
    }

    let (usage, tier) = response_usage_and_tier(metering, &resp_body);
    if let Some(u) = usage {
        merge_usage(&mut telemetry.usage, u);
    }
    telemetry.service_tier = tier;
    if telemetry.content_cap.is_some() && !bypass_uninspectable_output {
        telemetry.response_text = response_capture_text(protocol, &resp_body);
    }

    let mut response = Response::builder()
        .status(status)
        .body(Body::from(resp_body))
        .unwrap();
    copy_safe_headers(&resp_headers, response.headers_mut());
    if let Ok(hv) = HeaderValue::from_str(&client.request_id) {
        response
            .headers_mut()
            .insert(header::HeaderName::from_static("x-aibp-request-id"), hv);
    }

    telemetry.emit();
    Ok(response)
}

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

/// Authenticate the caller per the route's `auth_mode`, ending in a real
/// [`AuthenticatedKey`] in every mode.
async fn authenticate(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    route: &PassthroughRoute,
    headers: &HeaderMap,
    client: &crate::client_ip::ClientContext,
    method: &Method,
    path: &str,
) -> Result<AuthenticatedKey, ProxyError> {
    let ctx = crate::auth::DenialContext {
        method: method.as_str(),
        path,
        request_id: &client.request_id,
        source_ip: crate::auth::LazySourceIp::Ready(&client.source_ip),
    };
    match route.auth_mode {
        PassthroughAuthMode::GatewayKey => {
            // Read exactly as `/v1/*` reads it: the first credential header
            // present decides, never a fall-through to the next.
            let token = crate::auth::header_credential(headers).unwrap_or(Err(
                ProxyError::MissingAuth(crate::auth::AUTHORIZATION_LABEL),
            ))?;
            crate::auth::authenticate_token(state, &token, ctx).await
        }
        PassthroughAuthMode::HeaderKey => {
            let name = route.auth_header_name.as_deref().unwrap_or_default();
            let token = headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(|v| {
                    aibp_core::forwarded_headers::strip_bearer_scheme(v)
                        .unwrap_or(v)
                        .trim()
                        .to_string()
                })
                .filter(|v| !v.is_empty())
                .ok_or_else(|| ProxyError::MissingRouteAuthHeader(name.to_string()))?;
            crate::auth::authenticate_token(state, &token, ctx).await
        }
        PassthroughAuthMode::Anonymous => {
            let id = route.anonymous_key_id.as_deref().unwrap_or_default();
            let entry = snapshot.apikeys.get_by_id(id).ok_or_else(|| {
                // Operator misconfiguration, not a caller mistake — but
                // never an anonymous pass.
                ProxyError::InvalidRequest(format!(
                    "passthrough route {:?} anonymous key is not configured",
                    route.name
                ))
            })?;
            // The bound principal keeps its full lifecycle: a disabled or
            // expired anonymous key closes the route.
            if entry.value.disabled {
                return Err(ProxyError::ApiKeyDisabled);
            }
            if entry.value.expires_at.is_some() && entry.value.is_expired_at(chrono::Utc::now()) {
                return Err(ProxyError::ApiKeyExpired);
            }
            state.metrics.record_auth_decision("anonymous", true, "");
            let authed = AuthenticatedKey::new(snapshot, entry, None, true);
            // Verified credentials are noted inside `authenticate_token`;
            // a minted anonymous principal has to note itself, or a caller
            // that hangs up on an anonymous route files no row at all
            // (AIBP-Cloud#1571).
            crate::attribution::note_authenticated(&authed);
            Ok(authed)
        }
    }
}

/// Route-level source allowlist: unset means unrestricted (the schema
/// forces a non-empty list for `anonymous` routes).
fn source_allowed(route: &PassthroughRoute, source_ip: &str) -> bool {
    match route.source_cidrs.as_deref() {
        Some(ranges) if !ranges.is_empty() => crate::client_ip::ip_in_cidrs(source_ip, ranges),
        _ => true,
    }
}

// ---------------------------------------------------------------------------
// Protocol-aware body handling
// ---------------------------------------------------------------------------

/// Concatenated text content of an OpenAI-style `content` value: a plain
/// string, or an array of parts with `{"type":"text","text":...}`.
fn content_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// The captured text of ONE chat-envelope message: its content plus the
/// whole serialized `tool_calls` payload, and — when `reasoning` is set —
/// an assistant turn's replayed `reasoning_content`. Telemetry capture
/// only: guardrails read the source-preserving selectors below, which
/// leave tool-call ids out.
///
/// `reasoning` splits the two callers because this helper reads BOTH the
/// request's `messages[]` and the buffered response's `choices[].message`:
/// caller-replayed reasoning is request text and in scope, while reasoning
/// the model generated is out of the output-guardrail scope.
fn message_scan_text(msg: &serde_json::Value, reasoning: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    let content = msg
        .get("content")
        .map(|c| {
            if reasoning {
                request_content_text(c)
            } else {
                content_text(c)
            }
        })
        .unwrap_or_default();
    if !content.is_empty() {
        parts.push(content);
    }
    if let Some(tool_calls) = msg.get("tool_calls").filter(|t| !t.is_null()) {
        parts.push(tool_calls.to_string());
    }
    if reasoning {
        if let Some(r) = msg
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .filter(|r| !r.is_empty())
        {
            parts.push(r.to_string());
        }
    }
    parts.join("\n")
}

/// Request text of one chat-envelope `content` value, which on this
/// envelope may also be an Anthropic Messages block array: `text` blocks,
/// a `tool_result`'s own content, a replayed `tool_use`'s input, and a
/// replayed `thinking` block — the same slots the typed `/v1/messages`
/// route scans once it has parsed the body. Caller-replayed reasoning is
/// request text, as it is for `reasoning_content` above.
fn request_content_text(v: &serde_json::Value) -> String {
    let serde_json::Value::Array(blocks) = v else {
        return content_text(v);
    };
    blocks
        .iter()
        .filter_map(|b| match b.get("type").and_then(|t| t.as_str()) {
            Some("tool_result") => b.get("content").map(request_content_text),
            Some("tool_use") => b.get("input").map(|i| i.to_string()),
            Some("thinking" | "reasoning") if aibp_gateway::chat::is_reasoning_part(b) => {
                aibp_gateway::chat::reasoning_part_text(b)
            }
            Some("thinking") => b
                .get("thinking")
                .and_then(|t| t.as_str())
                .map(str::to_string),
            _ => b.get("text").and_then(|t| t.as_str()).map(str::to_string),
        })
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The generated text of a buffered Anthropic Messages response carried on
/// the chat envelope: its `text` blocks and each `tool_use` input.
/// `thinking` is generated reasoning and stays out of the output scan.
fn anthropic_message_output_text(v: &serde_json::Value) -> String {
    v.get("content")
        .and_then(|c| c.as_array())
        .into_iter()
        .flatten()
        .filter_map(|b| match b.get("type").and_then(|t| t.as_str()) {
            Some("text") => b.get("text").and_then(|t| t.as_str()).map(str::to_string),
            Some("tool_use") => b.get("input").map(|i| i.to_string()),
            _ => None,
        })
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The body envelope detected for one exchange. Not configuration:
/// detected per request from the body's top-level keys
/// ([`detect_protocol`]) and sticky for request extraction, stream frames,
/// capture, and usage. Buffered output guardrails independently classify the
/// response envelope, because a provider can return a different compatible
/// envelope than the request. Detection drives extraction only; the relay
/// forwards bytes verbatim regardless.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassthroughProtocol {
    /// No recognized envelope: guardrails scan every decoded JSON string
    /// value, falling back to one lossy-UTF-8 text when the body is not JSON;
    /// buffered responses are not probed for usage.
    /// A streamed opaque response reports usage from an explicit `usage`
    /// object, or — for the flat token shape agent backends use — only
    /// from a frame the server itself labels one (`event: token_usage`),
    /// see [`frame_delta`].
    Raw,
    /// OpenAI-compatible chat envelope (`messages`, streamed
    /// `choices[].delta.content`, final-chunk / response `usage`).
    OpenaiChat,
    /// Anthropic Messages envelope: a `messages` request addressed to a
    /// `…/messages` path or carrying `anthropic-version`
    /// ([`refine_request_protocol`]). Its guardrail and capture scans are
    /// the chat envelope's — those read both event shapes, which are
    /// disjoint — so the distinction matters for usage, whose cache
    /// counters sit BESIDE the prompt here rather than inside it.
    AnthropicMessages,
    /// OpenAI-compatible legacy completions / FIM envelope (`prompt` [+
    /// `suffix`], streamed `choices[].text`, `usage`).
    OpenaiCompletions,
    /// OpenAI Responses API envelope: `input` on the request, `output`
    /// items on the response, `response.output_text.delta` events while
    /// streaming, and `usage` in the `input_tokens`/`output_tokens`
    /// spelling — carried on the terminal `response.completed` event when
    /// the response streams.
    OpenaiResponses,
}

/// Detection preserves the safety outcome separately from the protocol hint.
/// A malformed root that merely resembles JSON cannot be treated as an opaque
/// raw request: doing so would turn a failed typed selector into a whole-body
/// scan and expose media fields to an external guardrail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonProbe {
    Raw,
    Protocol(PassthroughProtocol),
    Unevaluable(crate::json_splice::SpliceError),
}

/// Detect the request envelope from the body's top-level keys. The three
/// LLM envelopes are structurally exclusive — `messages`, `input` (a string
/// or an array) and `prompt` are each the required carrier field of exactly
/// one API — so real LLM traffic detects unambiguously, and everything else
/// (JSON-RPC, REST, rerank, DashScope native, non-JSON, empty/GET bodies)
/// is `Raw`; [`detect_raw_usage_shape`] then picks out the `Raw` bodies
/// whose unary response is still meterable. An unknown API colliding
/// with a carrier key costs nothing: detection drives extraction only,
/// and extraction degrades to the whole body when the detected shape
/// yields no text.
fn detect_protocol(body: &[u8]) -> PassthroughProtocol {
    // Do not materialize the entire document just to inspect its envelope:
    // a valid request can exceed serde_json::Value's nesting limit in an
    // unrelated forwarded field. The shallow source selector keeps the
    // chosen top-level carrier bounded while preserving the last-key behavior
    // of a JSON map.
    if raw_top_level_last_has_shape(body, "messages", false) {
        PassthroughProtocol::OpenaiChat
    } else if raw_top_level_last_has_shape(body, "input", true) {
        PassthroughProtocol::OpenaiResponses
    } else if raw_top_level_last_has_shape(body, "prompt", true) {
        PassthroughProtocol::OpenaiCompletions
    } else {
        PassthroughProtocol::Raw
    }
}

/// Split the `messages` envelope into OpenAI Chat and Anthropic Messages,
/// which share the request carrier. Anthropic is recognised from what its
/// SDKs always send: the `anthropic-version` header, or a request path
/// ending in `/messages` (`/v1/messages`, a provider-prefixed variant),
/// where OpenAI Chat ends in `/chat/completions`. Neither signal is
/// consulted for any other envelope.
///
/// This is the request-side hint; usage reads the response's own shape
/// first ([`response_usage`], [`frame_parts`]), so a request that carries
/// neither signal is still metered as Anthropic when the reply is one.
fn refine_request_protocol(
    protocol: PassthroughProtocol,
    path: &str,
    headers: &HeaderMap,
) -> PassthroughProtocol {
    if protocol == PassthroughProtocol::OpenaiChat
        && (headers.contains_key("anthropic-version")
            || path.trim_end_matches('/').ends_with("/messages"))
    {
        PassthroughProtocol::AnthropicMessages
    } else {
        protocol
    }
}

/// The two `messages` envelopes, which the guardrail and capture
/// extraction treat as one family.
fn is_messages_family(protocol: PassthroughProtocol) -> bool {
    matches!(
        protocol,
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages
    )
}

/// The concrete envelope carried by a buffered provider response. This is
/// intentionally distinct from [`detect_protocol`]: a Chat request may
/// receive a Responses body (and vice versa), so an output guardrail must
/// select visible text from what the provider actually returned.
fn resolve_buffered_response_protocol(
    request_protocol: PassthroughProtocol,
    body: &[u8],
) -> Result<PassthroughProtocol, crate::json_splice::SpliceError> {
    if matches!(request_protocol, PassthroughProtocol::Raw) {
        // Raw traffic deliberately retains its broad decoded-string scan.
        return Ok(PassthroughProtocol::Raw);
    }

    detect_buffered_response_protocol(body)
        .map_err(|_| crate::json_splice::SpliceError::unevaluable())?
        .ok_or_else(crate::json_splice::SpliceError::unevaluable)
}

/// Classify only providers' known response carriers. This uses source slices
/// rather than `Value`, so duplicate response carriers remain visible to the
/// existing selectors and opaque nested data never needs full deserialization.
fn detect_buffered_response_protocol(body: &[u8]) -> Result<Option<PassthroughProtocol>, ()> {
    let object_label = raw_top_level_unique_string(body, "object")?;
    let output = response_top_level_array_values(body, "output")?
        .map(|_| PassthroughProtocol::OpenaiResponses);
    let (has_choices, choices) = buffered_choices_response_protocol(body, object_label.as_deref())?;
    if output.is_some() && has_choices {
        // The two carriers name incompatible envelope families. Neither a
        // request hint nor an empty `choices` array may choose between them.
        return Err(());
    }
    let object = match object_label.as_deref() {
        // An object label only disambiguates an otherwise empty concrete
        // carrier. A bare label could be an opaque provider extension and
        // must not turn a typed fail-closed scan into an empty selector.
        Some("response") if output.is_some() => Some(PassthroughProtocol::OpenaiResponses),
        Some("chat.completion") if has_choices => Some(PassthroughProtocol::OpenaiChat),
        Some("text_completion") if has_choices => Some(PassthroughProtocol::OpenaiCompletions),
        Some("response" | "chat.completion" | "text_completion") => return Err(()),
        Some(_) | None => None,
    };
    let anthropic = match raw_top_level_unique_type(body)?.as_deref() {
        Some("message") => response_top_level_array_values(body, "content")?
            .is_some()
            .then_some(PassthroughProtocol::AnthropicMessages)
            .ok_or(())?,
        Some(_) | None => return select_buffered_response_protocol([output, choices, object]),
    };

    select_buffered_response_protocol([output, choices, object, Some(anthropic)])
}

fn select_buffered_response_protocol<const N: usize>(
    candidates: [Option<PassthroughProtocol>; N],
) -> Result<Option<PassthroughProtocol>, ()> {
    let mut selected = None;
    for candidate in candidates.into_iter().flatten() {
        if let Some(previous) = selected {
            // Chat `choices` beside an Anthropic `type: "message"` body name
            // two envelopes, and each selector reads only its own carrier —
            // so it is as unscannable as `output` beside `choices`.
            if previous != candidate {
                return Err(());
            }
        } else {
            selected = Some(candidate);
        }
    }
    Ok(selected)
}

/// Return every occurrence of a response carrier only when all values are
/// arrays. Repeated Responses and Chat carriers are deliberately retained:
/// the downstream selector scans every client-visible occurrence.
fn response_top_level_array_values<'a>(
    body: &'a [u8],
    key: &str,
) -> Result<Option<Vec<RawJson<'a>>>, ()> {
    let values = raw_top_level_value_refs(body, key).ok_or(())?;
    if values.is_empty() {
        return Ok(None);
    }
    if values
        .iter()
        .all(|value| value.get().trim_start().starts_with('['))
    {
        Ok(Some(values))
    } else {
        Err(())
    }
}

/// `choices[].message` and `choices[].text` are mutually exclusive response
/// envelopes. Empty choices need an explicit root `object` hint; they cannot
/// safely inherit the request's protocol.
fn buffered_choices_response_protocol(
    body: &[u8],
    object_label: Option<&str>,
) -> Result<(bool, Option<PassthroughProtocol>), ()> {
    let Some(arrays) = response_top_level_array_values(body, "choices")? else {
        return Ok((false, None));
    };
    let mut selected = None;
    for array in &arrays {
        for choice in raw_array_item_refs(array).ok_or(())? {
            if !raw_is_object(&choice) {
                return Err(());
            }
            let choice_body = choice.get().as_bytes();
            let message = raw_top_level_unique_object(choice_body, "message")?.is_some();
            let text = raw_top_level_unique_string(choice_body, "text")?.is_some();
            let candidate = match (message, text) {
                (true, false) => Some(PassthroughProtocol::OpenaiChat),
                (false, true) => Some(PassthroughProtocol::OpenaiCompletions),
                (false, false) => None,
                // Some compatibility Chat replies retain their legacy
                // `text` alongside the structured message. The response
                // label is the only safe disambiguator; a bare mixed choice
                // remains unevaluable rather than inheriting the request.
                (true, true) => match object_label {
                    Some("chat.completion") => Some(PassthroughProtocol::OpenaiChat),
                    Some("text_completion") => Some(PassthroughProtocol::OpenaiCompletions),
                    _ => return Err(()),
                },
            };
            if let Some(candidate) = candidate {
                if let Some(previous) = selected {
                    if previous != candidate {
                        return Err(());
                    }
                } else {
                    selected = Some(candidate);
                }
            }
        }
    }
    if matches!(selected, Some(PassthroughProtocol::OpenaiCompletions)) && arrays.len() != 1 {
        return Err(());
    }
    Ok((true, selected))
}

fn raw_json_container_like(body: &[u8]) -> bool {
    body.iter()
        .copied()
        .find(|byte| !matches!(*byte, b' ' | b'\t' | b'\n' | b'\r'))
        .is_some_and(|byte| matches!(byte, b'{' | b'['))
}

fn raw_json_scan_error(
    body: &[u8],
    error: crate::json_splice::SpliceError,
) -> crate::json_splice::SpliceError {
    if raw_json_container_like(body) && !error.is_unevaluable() {
        crate::json_splice::SpliceError::unevaluable()
    } else {
        error
    }
}

fn probe_json(body: &[u8]) -> JsonProbe {
    let protocol = detect_protocol(body);
    if !matches!(protocol, PassthroughProtocol::Raw) {
        return JsonProbe::Protocol(protocol);
    }
    if !raw_json_container_like(body) {
        return JsonProbe::Raw;
    }
    match crate::json_splice::validate_json(body) {
        Ok(()) => JsonProbe::Raw,
        Err(error) => JsonProbe::Unevaluable(raw_json_scan_error(body, error)),
    }
}

/// A `Raw` request whose `model` and unary JSON response usage the gateway
/// can still read. Consulted for model attribution and the BUFFERED
/// response's usage only — guardrail text, capture and every stream frame
/// keep the `Raw` treatment, so a streamed response reports tokens only
/// from a server-labelled usage frame, exactly as any opaque stream does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawUsageShape {
    /// Cohere-style rerank: top-level `query` beside a `documents` array
    /// (Cohere, Jina, DashScope's compatible rerank). Usage is read exactly
    /// as `/v1/rerank` reads it ([`crate::rerank::rerank_usage`]).
    Rerank,
    /// DashScope native service envelope: `{model, input: {…}, parameters}`
    /// (native rerank, multimodal embedding, …). Usage per
    /// [`dashscope_native_usage`].
    DashscopeNative,
}

/// Classify a body [`detect_protocol`] left `Raw`; `None` for any other
/// protocol, so the three LLM envelopes are never re-read.
fn detect_raw_usage_shape(protocol: PassthroughProtocol, body: &[u8]) -> Option<RawUsageShape> {
    if !matches!(protocol, PassthroughProtocol::Raw) {
        return None;
    }
    let v = serde_json::from_slice::<serde_json::Value>(body).ok()?;
    if v.get("documents").is_some_and(serde_json::Value::is_array) && v.get("query").is_some() {
        Some(RawUsageShape::Rerank)
    } else if v.get("model").is_some_and(serde_json::Value::is_string)
        && v.get("input").is_some_and(serde_json::Value::is_object)
    {
        Some(RawUsageShape::DashscopeNative)
    } else {
        None
    }
}

/// The protocol an exchange is METERED as: which typed endpoint's parser
/// reads its usage, and whether it belongs to the LLM metric tier.
///
/// Finer than [`PassthroughProtocol`], which picks the guardrail and capture
/// selectors: an embeddings request carries the Responses `input` key and an
/// image request the Completions `prompt` key, but their usage is read the
/// way `/v1/embeddings` and `/v1/images/*` read it. Identified by
/// [`metering_protocol`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Metering {
    /// Nothing identified: no usage is read, except an agent backend's
    /// server-labelled token frame ([`agent_token_usage`]).
    Opaque,
    Chat,
    Anthropic,
    Responses,
    Completions,
    Embeddings,
    Images,
    Rerank,
    /// DashScope's native service envelope: read by its own adapter, and
    /// outside the LLM tier because no typed endpoint serves it.
    DashscopeNative,
}

impl Metering {
    /// Whether the exchange is model inference of a kind a typed endpoint
    /// serves, and so belongs to the LLM request and token families.
    fn llm_tier(self) -> bool {
        !matches!(self, Metering::Opaque | Metering::DashscopeNative)
    }
}

/// Identify the metered protocol. The request path decides the two OpenAI
/// surfaces whose bodies carry another envelope's key — a path ending in
/// `/embeddings`, or in `/images/generations` / `/images/edits` (whose
/// multipart body is not JSON at all) — then the body: the raw rerank and
/// DashScope shapes, and otherwise the request envelope.
fn metering_protocol(
    protocol: PassthroughProtocol,
    raw_shape: Option<RawUsageShape>,
    path: &str,
) -> Metering {
    let path = path.trim_end_matches('/');
    if path.ends_with("/embeddings") {
        return Metering::Embeddings;
    }
    if path.ends_with("/images/generations") || path.ends_with("/images/edits") {
        return Metering::Images;
    }
    match raw_shape {
        Some(RawUsageShape::Rerank) => return Metering::Rerank,
        Some(RawUsageShape::DashscopeNative) => return Metering::DashscopeNative,
        None => {}
    }
    match protocol {
        PassthroughProtocol::Raw => Metering::Opaque,
        PassthroughProtocol::OpenaiChat => Metering::Chat,
        PassthroughProtocol::AnthropicMessages => Metering::Anthropic,
        PassthroughProtocol::OpenaiResponses => Metering::Responses,
        PassthroughProtocol::OpenaiCompletions => Metering::Completions,
    }
}

/// Cap on the recorded `requested_model` value. The body is the caller's,
/// so the alias is bounded before it reaches telemetry.
const REQUESTED_MODEL_CAP: usize = 128;

/// The model alias the caller addressed, from a DETECTED envelope's own
/// `model` field — what the typed endpoint serving that envelope records
/// as `UsageEvent::requested_model`.
///
/// Read only for a recognised envelope or [`RawUsageShape`]: an opaque
/// body's `model`-shaped key belongs to some other API and means nothing
/// the gateway can attribute.
/// The Prometheus side is already collapse-guarded (an unregistered name
/// folds to the `unresolved` sentinel), so an arbitrary alias here cannot
/// mint label cardinality.
fn body_model_name(
    protocol: PassthroughProtocol,
    raw_shape: Option<RawUsageShape>,
    body: &[u8],
) -> String {
    if matches!(protocol, PassthroughProtocol::Raw) && raw_shape.is_none() {
        return String::new();
    }
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(body) else {
        return String::new();
    };
    v.get("model")
        .and_then(|m| m.as_str())
        .map(|m| {
            m.chars()
                .filter(|c| !c.is_control())
                .take(REQUESTED_MODEL_CAP)
                .collect::<String>()
        })
        .unwrap_or_default()
}

fn append_scan_text(out: &mut String, text: &str) -> Option<()> {
    if text.is_empty() {
        return Some(());
    }
    let separator = if out.is_empty() { 0 } else { 1 };
    let next_len = out.len().checked_add(separator)?.checked_add(text.len())?;
    if next_len > MAX_RAW_SELECTOR_BYTES {
        return None;
    }
    out.try_reserve(next_len - out.len()).ok()?;
    if separator != 0 {
        out.push('\n');
    }
    out.push_str(text);
    Some(())
}

fn decoded_json_string_values(body: &[u8]) -> Option<String> {
    crate::json_splice::collect_string_values(body)
        .ok()
        .filter(|out| !out.is_empty())
}

fn try_raw_json_string_values(body: &[u8]) -> Result<String, crate::json_splice::SpliceError> {
    crate::json_splice::collect_string_values(body)
        .map_err(|error| raw_json_scan_error(body, error))
}

fn decoded_json_string_values_vec_where(
    body: &[u8],
    include: impl FnMut(&[crate::json_splice::PathSeg]) -> bool,
) -> Option<Vec<String>> {
    crate::json_splice::collect_string_values_where_vec(body, include)
        .ok()
        .filter(|out| !out.is_empty())
}

fn decoded_json_string_values_including_empty(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    match crate::json_splice::collect_string_values(body) {
        Ok(values) => Some(values),
        Err(error) => {
            if scan_error.is_none() {
                *scan_error = Some(error);
            }
            None
        }
    }
}

fn mark_unevaluable(scan_error: &mut Option<crate::json_splice::SpliceError>) {
    // A malformed typed carrier is not safe for a raw-body fallback either.
    // Preserve a depth error for observability, but turn every other selector
    // failure into the fail-closed class used at the dispatch boundary.
    if !scan_error.is_some_and(crate::json_splice::SpliceError::is_depth_exceeded) {
        *scan_error = Some(crate::json_splice::SpliceError::unevaluable());
    }
}

fn decoded_json_string_values_except_root_keys(
    body: &[u8],
    excluded: &[&str],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out = String::new();
    for value in raw_top_level_values_except(body, excluded)? {
        match crate::json_splice::collect_string_values(value.get().as_bytes()) {
            Ok(values) => append_scan_text(&mut out, &values)?,
            Err(error) => {
                if scan_error.is_none() {
                    *scan_error = Some(error);
                }
                return None;
            }
        }
    }
    Some(out)
}

/// A source fragment selected without asking serde to recursively skip an
/// arbitrary caller-controlled value. The shallow parser below uses bounded
/// stack space while crossing opaque image/document/reasoning payloads; a
/// fragment is only walked with `json_splice` once it is eligible for a
/// guardrail scan, which is where [`crate::json_splice::MAX_JSON_DEPTH`]
/// applies.
#[derive(Clone, Copy)]
struct RawJson<'a> {
    source: &'a str,
}

impl<'a> RawJson<'a> {
    fn get(self) -> &'a str {
        self.source
    }
}

// Source selectors retain only borrowed spans, but a wide array or repeated
// top-level carrier can still make their bookkeeping unbounded. Keep one
// shared budget for every selector collection and the nested Chat work list.
const MAX_RAW_SELECTOR_ITEMS: usize = crate::json_splice::MAX_JSON_SCAN_VALUES;
const MAX_RAW_SELECTOR_BYTES: usize = crate::json_splice::MAX_JSON_SCAN_TEXT_BYTES;
// Nested Anthropic tool-result carriers are selected from source-preserved
// spans. Cap their cumulative structural walk, not just the current work
// queue, so deeply nested valid JSON cannot make the selector re-scan every
// remaining suffix quadratically.
const MAX_NESTED_CONTENT_SELECTOR_WORK_BYTES: usize = MAX_RAW_SELECTOR_BYTES * 8;

fn raw_selector_push<'a>(
    values: &mut Vec<RawJson<'a>>,
    source_bytes: &mut usize,
    value: RawJson<'a>,
) -> Option<()> {
    if values.len() >= MAX_RAW_SELECTOR_ITEMS {
        return None;
    }
    let next_bytes = source_bytes.checked_add(value.get().len())?;
    if next_bytes > MAX_RAW_SELECTOR_BYTES {
        return None;
    }
    values.try_reserve(1).ok()?;
    *source_bytes = next_bytes;
    values.push(value);
    Some(())
}

/// Keep a structural source reference without charging the span's bytes to a
/// text-selector budget. Callers must only use this for a carrier that they
/// subsequently narrow to a selected text field; opaque siblings must not
/// make an otherwise valid carrier unevaluable merely because they are large.
fn raw_selector_push_ref<'a>(values: &mut Vec<RawJson<'a>>, value: RawJson<'a>) -> Option<()> {
    if values.len() >= MAX_RAW_SELECTOR_ITEMS {
        return None;
    }
    values.try_reserve(1).ok()?;
    values.push(value);
    Some(())
}

fn charge_nested_content_selector_work(total: &mut usize, bytes: usize) -> bool {
    let Some(next) = total.checked_add(bytes) else {
        return false;
    };
    if next > MAX_NESTED_CONTENT_SELECTOR_WORK_BYTES {
        return false;
    }
    *total = next;
    true
}

fn raw_skip_ws(bytes: &[u8], pos: &mut usize) {
    while bytes
        .get(*pos)
        .is_some_and(|byte| matches!(*byte, b' ' | b'\t' | b'\n' | b'\r'))
    {
        *pos += 1;
    }
}

fn raw_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    (bytes.get(start) == Some(&b'"')).then_some(())?;
    let mut pos = start + 1;
    while let Some(&byte) = bytes.get(pos) {
        match byte {
            b'"' => return Some(pos + 1),
            b'\\' => match bytes.get(pos + 1).copied()? {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => pos += 2,
                b'u' => {
                    let hex = bytes.get(pos + 2..pos + 6)?;
                    hex.iter().all(u8::is_ascii_hexdigit).then_some(())?;
                    pos += 6;
                }
                _ => return None,
            },
            0..=0x1f => return None,
            _ => pos += 1,
        }
    }
    None
}

/// Find one raw JSON value's end without recursively deserializing it. The
/// caller enforces object/array separators around the returned span. The
/// pairing stack is capped at the guardrail traversal bound; farther opaque
/// descendants keep only a depth count so an image/document can remain
/// source-preserved without allocating one selector frame per nested value.
fn raw_value_end(bytes: &[u8], start: usize) -> Option<usize> {
    match bytes.get(start).copied()? {
        b'"' => raw_string_end(bytes, start),
        b'{' | b'[' => {
            let mut pos = start;
            let mut frames = Vec::new();
            let mut opaque_depth = 0usize;
            while let Some(&byte) = bytes.get(pos) {
                match byte {
                    b'"' => pos = raw_string_end(bytes, pos)?,
                    b'{' | b'[' => {
                        if frames.len() < crate::json_splice::MAX_JSON_DEPTH {
                            frames.push(byte);
                        } else {
                            opaque_depth = opaque_depth.checked_add(1)?;
                        }
                        pos += 1;
                    }
                    b'}' | b']' => {
                        if opaque_depth > 0 {
                            opaque_depth -= 1;
                        } else {
                            let opener = frames.pop()?;
                            if !matches!((opener, byte), (b'{', b'}') | (b'[', b']')) {
                                return None;
                            }
                        }
                        pos += 1;
                        if frames.is_empty() && opaque_depth == 0 {
                            return Some(pos);
                        }
                    }
                    _ => pos += 1,
                }
            }
            None
        }
        _ => {
            let mut pos = start;
            while bytes.get(pos).is_some_and(|byte| {
                !matches!(*byte, b',' | b']' | b'}' | b' ' | b'\t' | b'\n' | b'\r')
            }) {
                pos += 1;
            }
            let token = bytes.get(start..pos)?;
            if token == b"true" || token == b"false" || token == b"null" {
                Some(pos)
            } else {
                crate::json_splice::is_json_number(token).then_some(pos)
            }
        }
    }
}

/// Visit a root object's source members without `RawValue` / `IgnoredAny`.
/// The caller-facing relay keeps opaque payloads raw, and this parser must do
/// the same rather than making their nesting a guardrail traversal.
fn raw_object_members<'a>(body: &'a [u8], mut visit: impl FnMut(&str, RawJson<'a>)) -> Option<()> {
    let source = std::str::from_utf8(body).ok()?;
    let bytes = source.as_bytes();
    let mut pos = 0;
    raw_skip_ws(bytes, &mut pos);
    (bytes.get(pos) == Some(&b'{')).then_some(())?;
    pos += 1;
    loop {
        raw_skip_ws(bytes, &mut pos);
        if bytes.get(pos) == Some(&b'}') {
            pos += 1;
            raw_skip_ws(bytes, &mut pos);
            return (pos == bytes.len()).then_some(());
        }
        let key_start = pos;
        let key_end = raw_string_end(bytes, key_start)?;
        let key = serde_json::from_slice::<String>(&bytes[key_start..key_end]).ok()?;
        pos = key_end;
        raw_skip_ws(bytes, &mut pos);
        (bytes.get(pos) == Some(&b':')).then_some(())?;
        pos += 1;
        raw_skip_ws(bytes, &mut pos);
        let value_start = pos;
        let value_end = raw_value_end(bytes, value_start)?;
        visit(
            &key,
            RawJson {
                source: &source[value_start..value_end],
            },
        );
        pos = value_end;
        raw_skip_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(b',') => pos += 1,
            Some(b'}') => {
                pos += 1;
                raw_skip_ws(bytes, &mut pos);
                return (pos == bytes.len()).then_some(());
            }
            _ => return None,
        }
    }
}

/// Source values of all occurrences of one top-level key. The shallow source
/// selector keeps repeated keys separate without recursively deserializing
/// unrelated forwarded fields.
fn raw_top_level_values<'a>(body: &'a [u8], wanted_key: &str) -> Option<Vec<RawJson<'a>>> {
    let mut values = Vec::new();
    let mut source_bytes = 0;
    let mut within_cap = true;
    raw_object_members(body, |key, value| {
        if within_cap && key == wanted_key {
            within_cap = raw_selector_push(&mut values, &mut source_bytes, value).is_some();
        }
    })?;
    within_cap.then_some(values)
}

/// Retaining a source fragment is a pointer copy, so nested carrier walks do
/// not copy their remaining `tool_result.content` suffixes.
fn raw_top_level_value_refs<'a>(body: &'a [u8], wanted_key: &str) -> Option<Vec<RawJson<'a>>> {
    let mut values = Vec::new();
    let mut within_cap = true;
    raw_object_members(body, |key, value| {
        if within_cap && key == wanted_key {
            within_cap = raw_selector_push_ref(&mut values, value).is_some();
        }
    })?;
    within_cap.then_some(values)
}

/// Source values of top-level keys other than `excluded`. Known opaque
/// carriers are skipped before their internals are traversed for a scan.
fn raw_top_level_values_except<'a>(body: &'a [u8], excluded: &[&str]) -> Option<Vec<RawJson<'a>>> {
    let mut values = Vec::new();
    let mut source_bytes = 0;
    let mut within_cap = true;
    raw_object_members(body, |key, value| {
        if within_cap && !excluded.contains(&key) {
            within_cap = raw_selector_push(&mut values, &mut source_bytes, value).is_some();
        }
    })?;
    within_cap.then_some(values)
}

/// Match the last source occurrence, the same duplicate-key convention a
/// materialized JSON map used before protocol detection became shallow.
/// `allow_string` is for the Responses and Completions bare-string forms;
/// Chat requires an array of messages.
fn raw_top_level_last_has_shape(body: &[u8], key: &str, allow_string: bool) -> bool {
    let mut last = None;
    raw_object_members(body, |candidate, value| {
        if candidate == key {
            last = Some(value);
        }
    })
    .and(last)
    .is_some_and(|value| match value.get().trim_start().as_bytes().first() {
        Some(b'[') => true,
        Some(b'"') => allow_string,
        _ => false,
    })
}

fn raw_is_object(raw: &RawJson<'_>) -> bool {
    raw.get().trim_start().starts_with('{')
}

fn raw_array_items<'a>(raw: &RawJson<'a>) -> Option<Vec<RawJson<'a>>> {
    let source = raw.get();
    let bytes = source.as_bytes();
    let mut pos = 0;
    raw_skip_ws(bytes, &mut pos);
    (bytes.get(pos) == Some(&b'[')).then_some(())?;
    pos += 1;
    let mut values = Vec::new();
    let mut source_bytes = 0;
    loop {
        raw_skip_ws(bytes, &mut pos);
        if bytes.get(pos) == Some(&b']') {
            pos += 1;
            raw_skip_ws(bytes, &mut pos);
            return (pos == bytes.len()).then_some(values);
        }
        let value_start = pos;
        let value_end = raw_value_end(bytes, value_start)?;
        raw_selector_push(
            &mut values,
            &mut source_bytes,
            RawJson {
                source: &source[value_start..value_end],
            },
        )?;
        pos = value_end;
        raw_skip_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(b',') => pos += 1,
            Some(b']') => {
                pos += 1;
                raw_skip_ws(bytes, &mut pos);
                return (pos == bytes.len()).then_some(values);
            }
            _ => return None,
        }
    }
}

fn raw_array_item_refs<'a>(raw: &RawJson<'a>) -> Option<Vec<RawJson<'a>>> {
    let source = raw.get();
    let bytes = source.as_bytes();
    let mut pos = 0;
    raw_skip_ws(bytes, &mut pos);
    (bytes.get(pos) == Some(&b'[')).then_some(())?;
    pos += 1;
    let mut values = Vec::new();
    loop {
        raw_skip_ws(bytes, &mut pos);
        if bytes.get(pos) == Some(&b']') {
            pos += 1;
            raw_skip_ws(bytes, &mut pos);
            return (pos == bytes.len()).then_some(values);
        }
        let value_start = pos;
        let value_end = raw_value_end(bytes, value_start)?;
        raw_selector_push_ref(
            &mut values,
            RawJson {
                source: &source[value_start..value_end],
            },
        )?;
        pos = value_end;
        raw_skip_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(b',') => pos += 1,
            Some(b']') => {
                pos += 1;
                raw_skip_ws(bytes, &mut pos);
                return (pos == bytes.len()).then_some(values);
            }
            _ => return None,
        }
    }
}

/// `true` only for an unambiguous typed item. Conflicting or non-string
/// duplicate `type` fields stay in the output scan rather than becoming a
/// way to hide content.
fn raw_object_has_only_types(raw: &RawJson<'_>, allowed: &[&str]) -> bool {
    let Some(values) = raw_top_level_values(raw.get().as_bytes(), "type") else {
        return false;
    };
    let mut types = values
        .into_iter()
        .map(|value| serde_json::from_str::<String>(value.get()).ok());
    let Some(Some(first)) = types.next() else {
        return false;
    };
    allowed.iter().any(|allowed| first == *allowed)
        && types.all(|kind| kind.as_deref() == Some(first.as_str()))
}

fn raw_top_level_unique_type(body: &[u8]) -> Result<Option<String>, ()> {
    let mut types = raw_top_level_values(body, "type")
        .ok_or(())?
        .into_iter()
        .map(|value| serde_json::from_str::<String>(value.get()).ok());
    let Some(Some(first)) = types.next() else {
        return Ok(None);
    };
    Ok(types
        .all(|kind| kind.as_deref() == Some(first.as_str()))
        .then_some(first))
}

fn raw_top_level_items_have_only_types(body: &[u8], key: &str, allowed: &[&str]) -> Option<bool> {
    let values = raw_top_level_values(body, key)?;
    Some(
        !values.is_empty()
            && values
                .iter()
                .all(|value| raw_object_has_only_types(value, allowed)),
    )
}

fn append_raw_string_value(out: &mut String, raw: &RawJson<'_>) -> Option<()> {
    append_scan_text(out, &serde_json::from_str::<String>(raw.get()).ok()?)?;
    Some(())
}

fn append_raw_top_level_strings(out: &mut String, body: &[u8], key: &str) -> Option<()> {
    for value in raw_top_level_values(body, key)? {
        // A valid but wrongly typed nominal text field must not make its
        // opaque object/array sibling content eligible for a whole-body raw
        // fallback at the guardrail boundary.
        if let Ok(value) = serde_json::from_str::<String>(value.get()) {
            append_scan_text(out, &value)?;
        }
    }
    Some(())
}

fn append_typed_top_level_strings(
    out: &mut String,
    body: &[u8],
    key: &str,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let Some(values) = raw_top_level_values(body, key) else {
        mark_unevaluable(scan_error);
        return None;
    };
    for value in values {
        let Ok(value) = serde_json::from_str::<String>(value.get()) else {
            mark_unevaluable(scan_error);
            return None;
        };
        append_scan_text(out, &value)?;
    }
    Some(())
}

fn raw_top_level_string_values(body: &[u8], key: &str) -> Option<Vec<String>> {
    let values = raw_top_level_values(body, key)?;
    let mut strings = Vec::new();
    strings.try_reserve(values.len()).ok()?;
    for value in values {
        strings.push(serde_json::from_str::<String>(value.get()).ok()?);
    }
    Some(strings)
}

fn raw_top_level_unique_string(body: &[u8], key: &str) -> Result<Option<String>, ()> {
    let mut values = raw_top_level_values(body, key).ok_or(())?;
    match values.len() {
        0 => Ok(None),
        1 => serde_json::from_str(values.pop().expect("one value").get())
            .map(Some)
            .map_err(|_| ()),
        _ => Err(()),
    }
}

fn raw_top_level_unique_index(body: &[u8], key: &str) -> Result<Option<usize>, ()> {
    let mut values = raw_top_level_values(body, key).ok_or(())?;
    match values.len() {
        0 => Ok(None),
        1 => serde_json::from_str(values.pop().expect("one value").get())
            .map(Some)
            .map_err(|_| ()),
        _ => Err(()),
    }
}

fn raw_top_level_unique_object<'a>(body: &'a [u8], key: &str) -> Result<Option<RawJson<'a>>, ()> {
    let mut values = raw_top_level_values(body, key).ok_or(())?;
    match values.len() {
        0 => Ok(None),
        1 => {
            let value = values.pop().expect("one value");
            raw_is_object(&value).then_some(value).map(Some).ok_or(())
        }
        _ => Err(()),
    }
}

fn raw_top_level_unique_array<'a>(body: &'a [u8], key: &str) -> Result<Option<RawJson<'a>>, ()> {
    let mut values = raw_top_level_values(body, key).ok_or(())?;
    match values.len() {
        0 => Ok(None),
        1 => {
            let value = values.pop().expect("one value");
            value
                .get()
                .trim_start()
                .starts_with('[')
                .then_some(value)
                .map(Some)
                .ok_or(())
        }
        _ => Err(()),
    }
}

/// Like [`raw_top_level_unique_array`], but retains the carrier by reference
/// so a large opaque extension inside it cannot exhaust the selected-text
/// budget before the selector reaches the text field.
fn raw_top_level_unique_array_ref<'a>(
    body: &'a [u8],
    key: &str,
) -> Result<Option<RawJson<'a>>, ()> {
    let mut values = raw_top_level_value_refs(body, key).ok_or(())?;
    match values.len() {
        0 => Ok(None),
        1 => {
            let value = values.pop().expect("one value");
            value
                .get()
                .trim_start()
                .starts_with('[')
                .then_some(value)
                .map(Some)
                .ok_or(())
        }
        _ => Err(()),
    }
}

/// The typed content extractors inspect a bare string or the direct `text`
/// field of typed parts. Keep that boundary when walking raw source, so image
/// and document payloads never reach external guardrails as text.
fn append_raw_text_value(
    out: &mut String,
    raw: &RawJson<'_>,
    strict_content_parts: bool,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let value = raw.get().trim_start();
    if value.starts_with('"') {
        return append_raw_string_value(out, raw);
    }
    if !value.starts_with('[') {
        return Some(());
    }
    for part in raw_array_items(raw)? {
        if !raw_is_object(&part) {
            if strict_content_parts {
                mark_unevaluable(scan_error);
                return None;
            }
            continue;
        }
        let part_body = part.get().as_bytes();
        let kind = match raw_top_level_unique_type(part_body) {
            Ok(kind) => kind,
            Err(()) => {
                mark_unevaluable(scan_error);
                return None;
            }
        };
        if strict_content_parts && matches!(kind.as_deref(), Some("input_text" | "text")) {
            append_typed_top_level_strings(out, part_body, "text", scan_error)?;
        } else {
            append_raw_top_level_strings(out, part_body, "text")?;
        }
    }
    Some(())
}

/// Source-preserving request text from Anthropic-compatible content blocks.
/// It mirrors [`request_content_text`]: `text`, nested `tool_result`, a
/// `tool_use` input, and plaintext `thinking` are input; image/document and
/// signed `redacted_thinking` payloads are deliberately opaque. An ambiguous
/// duplicate `type` is scanned as source rather than becoming a bypass.
fn append_chat_request_content_strings(
    out: &mut String,
    content: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    enum Work<'a> {
        Content { value: RawJson<'a>, depth: usize },
        Block { value: RawJson<'a>, depth: usize },
    }

    // `tool_result.content` can itself contain another `tool_result`. Keep
    // that caller-controlled nesting off the Rust call stack. This measures
    // the content-carrier depth, while a wide valid array stays valid just as
    // it does for the byte scanner's frame stack. A carrier at the cap still
    // scans; only one more nested carrier is unevaluable.
    let mut work = Vec::new();
    let mut selector_work_bytes = 0;
    let initial_bytes = content.get().len();
    if initial_bytes > MAX_RAW_SELECTOR_BYTES || work.try_reserve(1).is_err() {
        mark_unevaluable(scan_error);
        return None;
    }
    work.push((
        Work::Content {
            value: *content,
            depth: 0,
        },
        initial_bytes,
    ));
    let mut work_bytes = initial_bytes;
    while let Some((work_item, item_bytes)) = work.pop() {
        work_bytes = work_bytes.saturating_sub(item_bytes);
        match work_item {
            Work::Content { value, depth } => {
                let value_text = value.get().trim_start();
                if value_text.starts_with('"') {
                    append_raw_string_value(out, &value)?;
                    continue;
                }
                if !value_text.starts_with('[') {
                    // `null` is the normal empty assistant-content shape;
                    // every other non-string/non-array carrier cannot be
                    // selected without treating arbitrary source as text.
                    if value_text != "null" {
                        mark_unevaluable(scan_error);
                        return None;
                    }
                    continue;
                }
                // Push backwards so the LIFO work stack preserves the
                // previous depth-first, source-order traversal.
                if !charge_nested_content_selector_work(&mut selector_work_bytes, value.get().len())
                {
                    mark_unevaluable(scan_error);
                    return None;
                }
                let Some(blocks) = raw_array_item_refs(&value) else {
                    mark_unevaluable(scan_error);
                    return None;
                };
                for block in blocks.into_iter().rev() {
                    let block_bytes = block.get().len();
                    let Some(next_bytes) = work_bytes.checked_add(block_bytes) else {
                        mark_unevaluable(scan_error);
                        return None;
                    };
                    if work.len() >= MAX_RAW_SELECTOR_ITEMS
                        || next_bytes > MAX_RAW_SELECTOR_BYTES
                        || work.try_reserve(1).is_err()
                    {
                        mark_unevaluable(scan_error);
                        return None;
                    }
                    work_bytes = next_bytes;
                    work.push((
                        Work::Block {
                            value: block,
                            depth,
                        },
                        block_bytes,
                    ));
                }
            }
            Work::Block {
                value: block,
                depth,
            } => {
                if !raw_is_object(&block) {
                    mark_unevaluable(scan_error);
                    return None;
                }
                let block_body = block.get().as_bytes();
                if !charge_nested_content_selector_work(&mut selector_work_bytes, block_body.len())
                {
                    mark_unevaluable(scan_error);
                    return None;
                }
                let Some(types) = raw_top_level_values(block_body, "type") else {
                    mark_unevaluable(scan_error);
                    return None;
                };
                if !charge_nested_content_selector_work(&mut selector_work_bytes, block_body.len())
                {
                    mark_unevaluable(scan_error);
                    return None;
                }
                let kind = match raw_top_level_unique_type(block_body) {
                    Ok(kind) => kind,
                    Err(()) => {
                        mark_unevaluable(scan_error);
                        return None;
                    }
                };
                if !types.is_empty() && kind.is_none() {
                    append_scan_text(
                        out,
                        &decoded_json_string_values_including_empty(block_body, scan_error)?,
                    )?;
                    continue;
                }
                match kind.as_deref() {
                    Some("redacted_thinking") => {}
                    Some("tool_result") => {
                        if !charge_nested_content_selector_work(
                            &mut selector_work_bytes,
                            block_body.len(),
                        ) {
                            mark_unevaluable(scan_error);
                            return None;
                        }
                        let Some(nested) = raw_top_level_value_refs(block_body, "content") else {
                            mark_unevaluable(scan_error);
                            return None;
                        };
                        if nested.is_empty() {
                            continue;
                        }
                        let Some(depth) = depth
                            .checked_add(1)
                            .filter(|depth| *depth <= crate::json_splice::MAX_JSON_DEPTH)
                        else {
                            if scan_error.is_none() {
                                *scan_error =
                                    Some(crate::json_splice::SpliceError::depth_exceeded());
                            }
                            return None;
                        };
                        for nested in nested.into_iter().rev() {
                            let nested_bytes = nested.get().len();
                            let Some(next_bytes) = work_bytes.checked_add(nested_bytes) else {
                                mark_unevaluable(scan_error);
                                return None;
                            };
                            if work.len() >= MAX_RAW_SELECTOR_ITEMS
                                || next_bytes > MAX_RAW_SELECTOR_BYTES
                                || work.try_reserve(1).is_err()
                            {
                                mark_unevaluable(scan_error);
                                return None;
                            }
                            work_bytes = next_bytes;
                            work.push((
                                Work::Content {
                                    value: nested,
                                    depth,
                                },
                                nested_bytes,
                            ));
                        }
                    }
                    Some("tool_use") => {
                        if !charge_nested_content_selector_work(
                            &mut selector_work_bytes,
                            block_body.len(),
                        ) {
                            mark_unevaluable(scan_error);
                            return None;
                        }
                        let Some(inputs) = raw_top_level_values(block_body, "input") else {
                            mark_unevaluable(scan_error);
                            return None;
                        };
                        for input in inputs {
                            append_scan_text(
                                out,
                                &decoded_json_string_values_including_empty(
                                    input.get().as_bytes(),
                                    scan_error,
                                )?,
                            )?;
                        }
                    }
                    Some("thinking") => {
                        append_reasoning_part_strings(out, block_body, "thinking", scan_error)?
                    }
                    Some("reasoning") => {
                        append_reasoning_part_strings(out, block_body, "summary", scan_error)?;
                        append_raw_top_level_strings(out, block_body, "text")?
                    }
                    Some("text") => {
                        append_typed_top_level_strings(out, block_body, "text", scan_error)?
                    }
                    _ => append_raw_top_level_strings(out, block_body, "text")?,
                }
            }
        }
    }
    Some(())
}

/// Request text of a replayed reasoning part's `key`: an Anthropic
/// `thinking` string, or the entry array of Mistral's `thinking` and
/// Databricks' `reasoning.summary` — each entry's `text`, every duplicate
/// included, the same text the typed chat route reads through
/// `aibp_gateway::chat::reasoning_part_slots`. A signed entry is scanned
/// too; nothing on this route is rewritten. Opaque members beside the text
/// (`signature`, `encrypted_content`) are never scan text. A carrier of
/// another shape is read the same way rather than refused: an object for
/// its `text`, a bare string as text, anything else as nothing.
fn append_reasoning_part_strings(
    out: &mut String,
    block_body: &[u8],
    key: &str,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let Some(values) = raw_top_level_values(block_body, key) else {
        mark_unevaluable(scan_error);
        return None;
    };
    for value in values {
        match raw_array_item_refs(&value) {
            Some(entries) => {
                for entry in entries {
                    append_reasoning_entry_strings(out, &entry, scan_error)?;
                }
            }
            None if value.get().trim_start().starts_with('[') => {
                mark_unevaluable(scan_error);
                return None;
            }
            None => append_reasoning_entry_strings(out, &value, scan_error)?,
        }
    }
    Some(())
}

fn append_reasoning_entry_strings(
    out: &mut String,
    entry: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let source = entry.get().trim_start();
    if raw_is_object(entry) {
        let Some(texts) = raw_top_level_values(entry.get().as_bytes(), "text") else {
            mark_unevaluable(scan_error);
            return None;
        };
        for text in texts {
            append_scan_text(
                out,
                &decoded_json_string_values_including_empty(text.get().as_bytes(), scan_error)?,
            )?;
        }
    } else if source.starts_with('"') {
        let Ok(decoded) = serde_json::from_str::<String>(source) else {
            mark_unevaluable(scan_error);
            return None;
        };
        append_scan_text(out, &decoded)?;
    }
    Some(())
}

fn append_chat_request_message_strings(
    out: &mut String,
    message: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !raw_is_object(message) {
        mark_unevaluable(scan_error);
        return None;
    }
    let message_body = message.get().as_bytes();
    append_scan_text(
        out,
        &decoded_json_string_values_except_root_keys(
            message_body,
            &[
                "content",
                "tool_calls",
                "reasoning_content",
                "reasoning",
                "tool_call_id",
            ],
            scan_error,
        )?,
    )?;
    let Some(contents) = raw_top_level_values(message_body, "content") else {
        mark_unevaluable(scan_error);
        return None;
    };
    for content in contents {
        append_chat_request_content_strings(out, &content, scan_error)?;
    }
    let Some(tool_calls) = raw_top_level_values(message_body, "tool_calls") else {
        mark_unevaluable(scan_error);
        return None;
    };
    for tool_calls in tool_calls {
        append_chat_request_tool_call_strings(out, &tool_calls, scan_error)?;
    }
    append_raw_top_level_strings(out, message_body, "reasoning_content")?;
    Some(())
}

/// Every string of a replayed `tool_calls` carrier except each call's id
/// keys: a tool-call id is an opaque handle, never scan text.
fn append_chat_request_tool_call_strings(
    out: &mut String,
    tool_calls: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !tool_calls.get().trim_start().starts_with('[') {
        return append_scan_text(
            out,
            &decoded_json_string_values_including_empty(tool_calls.get().as_bytes(), scan_error)?,
        );
    }
    let Some(calls) = raw_array_items(tool_calls) else {
        mark_unevaluable(scan_error);
        return None;
    };
    for call in calls {
        let text = if raw_is_object(&call) {
            decoded_json_string_values_except_root_keys(
                call.get().as_bytes(),
                &aibp_gateway::tool_calls::TOOL_CALL_ID_KEYS,
                scan_error,
            )?
        } else {
            decoded_json_string_values_including_empty(call.get().as_bytes(), scan_error)?
        };
        append_scan_text(out, &text)?;
    }
    Some(())
}

fn decoded_chat_request_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out = decoded_json_string_values_except_root_keys(
        body,
        &["model", "system", "messages"],
        scan_error,
    )?;
    let Some(system_values) = raw_top_level_values(body, "system") else {
        mark_unevaluable(scan_error);
        return None;
    };
    for system in system_values {
        append_chat_request_content_strings(&mut out, &system, scan_error)?;
    }
    let Some(message_values) = raw_top_level_values(body, "messages") else {
        mark_unevaluable(scan_error);
        return None;
    };
    for array in message_values {
        // The selected (last) carrier made this a Chat envelope. Preserve
        // other duplicate source values without turning a malformed earlier
        // carrier into a whole-body fallback that exposes opaque media.
        let Some(messages) = raw_array_items(&array) else {
            mark_unevaluable(scan_error);
            return None;
        };
        for message in messages {
            append_chat_request_message_strings(&mut out, &message, scan_error)?;
        }
    }
    Some(out)
}

fn append_responses_item_strings(
    out: &mut String,
    item: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !raw_is_object(item) {
        mark_unevaluable(scan_error);
        return None;
    }
    let item_body = item.get().as_bytes();
    let text_keys = [
        "content",
        "output",
        "reason",
        "summary",
        "name",
        "arguments",
        "input",
    ];
    // Opaque handles and ciphertext are never scan text, matching the typed
    // `/v1/responses` scan: `call_id` / `approval_request_id` on every item,
    // the `id` of a tool call, tool result, item reference, MCP approval
    // request or reasoning item, and a reasoning item's `encrypted_content`.
    let kind = raw_top_level_unique_type(item_body).ok().flatten();
    let kind = kind.as_deref().unwrap_or_default();
    let mut excluded = text_keys.to_vec();
    excluded.extend(["call_id", "approval_request_id"]);
    if kind.ends_with("_call")
        || kind.ends_with("_call_output")
        || matches!(
            kind,
            "item_reference" | "mcp_approval_request" | "reasoning"
        )
    {
        excluded.push("id");
    }
    if kind == "reasoning" {
        excluded.push("encrypted_content");
    }
    append_scan_text(
        out,
        &decoded_json_string_values_except_root_keys(item_body, &excluded, scan_error)?,
    )?;
    for key in text_keys {
        for value in raw_top_level_values(item_body, key)? {
            append_raw_text_value(out, &value, key == "content", scan_error)?;
        }
    }
    Some(())
}

fn decoded_responses_request_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out =
        decoded_json_string_values_except_root_keys(body, &["model", "input"], scan_error)?;
    for input in raw_top_level_values(body, "input")? {
        let value = input.get().trim_start();
        if value.starts_with('"') {
            append_raw_string_value(&mut out, &input)?;
        } else if value.starts_with('[') {
            for item in raw_array_items(&input)? {
                append_responses_item_strings(&mut out, &item, scan_error)?;
            }
        } else {
            mark_unevaluable(scan_error);
            return None;
        }
    }
    Some(out)
}

fn decoded_completions_request_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out = decoded_json_string_values_except_root_keys(
        body,
        &["model", "prompt", "suffix"],
        scan_error,
    )?;
    for prompt in raw_top_level_values(body, "prompt")? {
        let value = prompt.get().trim_start();
        if value.starts_with('"') {
            append_raw_string_value(&mut out, &prompt)?;
        } else if value.starts_with('[') {
            for part in raw_array_items(&prompt)? {
                if part.get().trim_start().starts_with('"') {
                    append_raw_string_value(&mut out, &part)?;
                }
            }
        }
    }
    append_raw_top_level_strings(&mut out, body, "suffix")?;
    Some(out)
}

/// The request text a guardrail scans, per the detected envelope.
///
/// The route relays source bytes verbatim, while `serde_json::Value` drops
/// duplicate keys and stops at its default nesting limit. Scan decoded source
/// values while preserving typed opaque boundaries: signed Anthropic
/// `redacted_thinking`, image, and document payloads are not caller text.
fn request_guardrail_text_with_scan_error(
    protocol: PassthroughProtocol,
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> String {
    let raw = || String::from_utf8_lossy(body).into_owned();
    match protocol {
        PassthroughProtocol::Raw => decoded_json_string_values(body).unwrap_or_else(raw),
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            // A malformed Chat carrier is unevaluable rather than a reason
            // to send its opaque media source through an input guardrail.
            match decoded_chat_request_string_values(body, scan_error) {
                Some(text) => text,
                None => {
                    mark_unevaluable(scan_error);
                    String::new()
                }
            }
        }
        PassthroughProtocol::OpenaiCompletions => {
            match decoded_completions_request_string_values(body, scan_error) {
                Some(text) => text,
                None => {
                    mark_unevaluable(scan_error);
                    String::new()
                }
            }
        }
        PassthroughProtocol::OpenaiResponses => {
            match decoded_responses_request_string_values(body, scan_error) {
                Some(text) => text,
                None => {
                    mark_unevaluable(scan_error);
                    String::new()
                }
            }
        }
    }
}

fn request_guardrail_text(protocol: PassthroughProtocol, body: &[u8]) -> String {
    let mut ignored_scan_error = None;
    request_guardrail_text_with_scan_error(protocol, body, &mut ignored_scan_error)
}

/// Like [`request_guardrail_text`], but preserves scanner failures from the
/// exact typed source selectors that read a value for input inspection.
fn try_request_guardrail_text(
    protocol: PassthroughProtocol,
    body: &[u8],
) -> Result<String, crate::json_splice::SpliceError> {
    if matches!(protocol, PassthroughProtocol::Raw) {
        return try_raw_json_string_values(body);
    }
    let mut scan_error = None;
    let text = request_guardrail_text_with_scan_error(protocol, body, &mut scan_error);
    scan_error.map_or(Ok(text), Err)
}

/// Return the string field which an explicitly typed Chat content part
/// exposes to the client. Image, audio, file, and future part types stay
/// opaque at the external output-guardrail boundary.
fn chat_visible_content_part_field(kind: &str) -> Option<&'static str> {
    match kind {
        "text" => Some("text"),
        "refusal" => Some("refusal"),
        _ => None,
    }
}

/// Append a Chat `content` value that is known to be client-visible output.
/// A bare string is the Chat response's ordinary text shape; array entries
/// need one unambiguous known discriminator before their text or refusal
/// field may cross the output-guardrail boundary.
fn append_chat_visible_content_strings(out: &mut String, content: &RawJson<'_>) -> Option<()> {
    let value = content.get().trim_start();
    if value.starts_with('"') {
        return append_raw_string_value(out, content);
    }
    if !value.starts_with('[') {
        return Some(());
    }
    for part in raw_array_items(content)? {
        if !raw_is_object(&part) {
            continue;
        }
        let part_body = part.get().as_bytes();
        if let Some(field) = raw_top_level_unique_type(part_body)
            .ok()?
            .as_deref()
            .and_then(chat_visible_content_part_field)
        {
            append_raw_top_level_strings(out, part_body, field)?;
        }
    }
    Some(())
}

/// The stream can omit a tool-call's discriminator after its first delta.
/// Accept that continuation shape, but never let an explicit unknown or
/// conflicting type borrow a function/custom field as visible tool text.
fn chat_tool_continuation_fields(body: &[u8]) -> Option<&'static [(&'static str, &'static str)]> {
    let types = raw_top_level_values(body, "type")?;
    match raw_top_level_unique_type(body).ok()?.as_deref() {
        Some("function") => Some(&[("function", "arguments")]),
        Some("custom") => Some(&[("custom", "input")]),
        None if types.is_empty() => Some(&[("function", "arguments"), ("custom", "input")]),
        _ => Some(&[]),
    }
}

fn append_chat_tool_call_strings(out: &mut String, tool_calls: &RawJson<'_>) -> Option<()> {
    if !tool_calls.get().trim_start().starts_with('[') {
        return Some(());
    }
    for tool_call in raw_array_items(tool_calls)? {
        if !raw_is_object(&tool_call) {
            continue;
        }
        let tool_body = tool_call.get().as_bytes();
        for (container, field) in chat_tool_continuation_fields(tool_body)? {
            for payload in raw_top_level_values(tool_body, container)? {
                if !raw_is_object(&payload) {
                    continue;
                }
                let payload_body = payload.get().as_bytes();
                append_raw_top_level_strings(out, payload_body, "name")?;
                append_raw_top_level_strings(out, payload_body, field)?;
            }
        }
    }
    Some(())
}

/// Preserve the pre-`tool_calls` Chat tool shape without widening the
/// response walk beyond its explicit `name` and `arguments` fields.
fn append_chat_legacy_function_call_strings(
    out: &mut String,
    function_call: &RawJson<'_>,
) -> Option<()> {
    if !raw_is_object(function_call) {
        return Some(());
    }
    let function_body = function_call.get().as_bytes();
    append_raw_top_level_strings(out, function_body, "name")?;
    append_raw_top_level_strings(out, function_body, "arguments")?;
    Some(())
}

fn append_chat_output_message_strings(out: &mut String, message: &RawJson<'_>) -> Option<()> {
    if !raw_is_object(message) {
        return Some(());
    }
    let message_body = message.get().as_bytes();
    for content in raw_top_level_values(message_body, "content")? {
        append_chat_visible_content_strings(out, &content)?;
    }
    // OpenAI Chat also exposes a refusal as a direct message member rather
    // than a typed content part.
    append_raw_top_level_strings(out, message_body, "refusal")?;
    for tool_calls in raw_top_level_values(message_body, "tool_calls")? {
        append_chat_tool_call_strings(out, &tool_calls)?;
    }
    for function_call in raw_top_level_values(message_body, "function_call")? {
        append_chat_legacy_function_call_strings(out, &function_call)?;
    }
    Some(())
}

/// Anthropic Messages replies can travel through a Chat passthrough route.
/// Their generated text and tool-use payloads are visible output; all other
/// content-block kinds remain opaque.
fn append_anthropic_output_content_strings(
    out: &mut String,
    content: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !content.get().trim_start().starts_with('[') {
        return Some(());
    }
    for block in raw_array_items(content)? {
        if !raw_is_object(&block) {
            continue;
        }
        let block_body = block.get().as_bytes();
        match raw_top_level_unique_type(block_body).ok()?.as_deref() {
            Some("text") => append_raw_top_level_strings(out, block_body, "text")?,
            Some("tool_use") => {
                append_raw_top_level_strings(out, block_body, "name")?;
                for input in raw_top_level_values(block_body, "input")? {
                    append_scan_text(
                        out,
                        &decoded_json_string_values_including_empty(
                            input.get().as_bytes(),
                            scan_error,
                        )?,
                    )?;
                }
            }
            Some(_) | None => {}
        }
    }
    Some(())
}

/// OpenAI Completions exposes generated text only through a top-level
/// `choices` array. Do not use a broad JSON-string collection here: an
/// otherwise-valid provider extension may contain image, audio, or other
/// opaque data that must never cross an external output-guardrail boundary.
///
/// Unlike the Chat selector, a detected Completions response has no other
/// compatible response envelope. Its `choices` carrier is therefore required
/// and must be unambiguous; a malformed, repeated, or over-cap selector is
/// unevaluable rather than a reason to scan arbitrary source fields.
fn decoded_completions_response_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let choices = match raw_top_level_unique_array_ref(body, "choices") {
        Ok(Some(choices)) => choices,
        Ok(None) | Err(()) => {
            mark_unevaluable(scan_error);
            return None;
        }
    };
    let choices = match raw_array_item_refs(&choices) {
        Some(choices) => choices,
        None => {
            mark_unevaluable(scan_error);
            return None;
        }
    };
    let mut out = String::new();
    for choice in choices {
        if !raw_is_object(&choice) {
            mark_unevaluable(scan_error);
            return None;
        }
        match raw_top_level_unique_string(choice.get().as_bytes(), "text") {
            Ok(Some(text)) => append_scan_text(&mut out, &text)?,
            // An empty choice has no generated text to inspect. It is not a
            // reason to widen the output selector to another field.
            Ok(None) => {}
            Err(()) => {
                mark_unevaluable(scan_error);
                return None;
            }
        }
    }
    Some(out)
}

fn decoded_chat_response_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out = String::new();
    let choices = raw_top_level_values(body, "choices")?;
    let has_chat_choices = choices
        .iter()
        .any(|choices| choices.get().trim_start().starts_with('['));
    for array in choices {
        let choices = raw_array_items(&array)?;
        for choice in choices {
            if !raw_is_object(&choice) {
                continue;
            }
            for message in raw_top_level_values(choice.get().as_bytes(), "message")? {
                append_chat_output_message_strings(&mut out, &message)?;
            }
        }
    }
    if !has_chat_choices && raw_top_level_unique_type(body).ok()?.as_deref() == Some("message") {
        for content in raw_top_level_values(body, "content")? {
            append_anthropic_output_content_strings(&mut out, &content, scan_error)?;
        }
    }
    Some(out)
}

/// One direct Responses stream carrier that exposes client-visible output.
/// `content_index` separates text/refusal parts; tool calls are item-scoped.
#[derive(Clone, Copy)]
struct ResponsesDirectStreamEvent {
    fields: &'static [&'static str],
    content_index: bool,
}

fn responses_direct_stream_event(kind: &str) -> Option<ResponsesDirectStreamEvent> {
    match kind {
        "response.output_text.delta" | "response.refusal.delta" => {
            Some(ResponsesDirectStreamEvent {
                fields: &["delta"],
                content_index: true,
            })
        }
        "response.output_text.done" => Some(ResponsesDirectStreamEvent {
            fields: &["text"],
            content_index: true,
        }),
        "response.refusal.done" => Some(ResponsesDirectStreamEvent {
            fields: &["refusal"],
            content_index: true,
        }),
        "response.function_call_arguments.delta" | "response.mcp_call_arguments.delta" => {
            Some(ResponsesDirectStreamEvent {
                fields: &["delta"],
                content_index: false,
            })
        }
        "response.function_call_arguments.done" => Some(ResponsesDirectStreamEvent {
            fields: &["name", "arguments"],
            content_index: false,
        }),
        "response.mcp_call_arguments.done" => Some(ResponsesDirectStreamEvent {
            fields: &["arguments"],
            content_index: false,
        }),
        "response.custom_tool_call_input.delta" => Some(ResponsesDirectStreamEvent {
            fields: &["delta"],
            content_index: false,
        }),
        "response.custom_tool_call_input.done" => Some(ResponsesDirectStreamEvent {
            fields: &["input"],
            content_index: false,
        }),
        _ => None,
    }
}

fn responses_stream_event_is_visible(kind: &str) -> bool {
    responses_direct_stream_event(kind).is_some()
        || matches!(
            kind,
            "response.content_part.added"
                | "response.content_part.done"
                | "response.output_item.added"
                | "response.output_item.done"
