//! `/v1/realtime` — OpenAI Realtime WebSocket relay (#721,
//! AIBP-Cloud#873 §⑤).
//!
//! Authenticates on connect, resolves the target Model from `?model=`,
//! opens the provider WebSocket and relays frames bidirectionally.
//!
//! The relay is verbatim with one exception, `session.model` — see
//! [`restamp_session_model_out`] and its mirror.
//!
//! ## Protocol scope
//!
//! v1 relays the **OpenAI Realtime wire protocol**: adapter `openai`
//! (api.openai.com and any OpenAI-compatible `api_base`, which covers
//! xAI-style vendors) and `azure-openai` (`{base}/openai/realtime
//! ?api-version=…&deployment=…`, `api-key` header). Gemini Live / AWS
//! Bedrock speak entirely different session/event models and need a
//! cross-protocol translation layer (LiteLLM ships those as dedicated
//! per-provider `transform_realtime_request/response` modules) — that is
//! a separate feature, not part of this endpoint.
//!
//! OpenAI's Realtime API is GA and its GA endpoint **rejects**
//! `openai-beta: realtime=v1` (`beta_api_shape_disabled`), so the
//! gateway does not send it on its own. Beta and GA use different event
//! vocabularies, so the opt-in belongs to the caller that parses those
//! events: a client that sends the beta opt-in — as the `openai-beta`
//! header, or as the `openai-beta.realtime-v1` subprotocol item that the
//! browser flow uses — has it forwarded upstream, and nothing else does.
//!
//! ## Auth
//!
//! Two credential channels, checked before the upgrade completes:
//!
//! 1. `Authorization: Bearer <key>` / `x-api-key` headers — server-side
//!    clients (LiteLLM parity: `user_api_key_auth_websocket`).
//! 2. The `sec-websocket-protocol` item `openai-insecure-api-key.<key>`
//!    — browser clients cannot set headers; this is the documented
//!    OpenAI browser flow. The gateway echoes the `realtime` subprotocol
//!    when offered.
//!
//! Auth/ACL/quota failures reject the HTTP upgrade itself (401/403/429
//! envelope) rather than accept-then-close-1008: same enforcement point,
//! observable to every WS client as a failed handshake.
//!
//! ## Forwarded client headers
//!
//! The ProviderKey's `request.forward_client_headers` applies here as on
//! every other `/v1/*` face: the named headers ride the upstream
//! handshake, and a named credential slot displaces the ProviderKey's own
//! rather than joining it. The handshake slots this surface owns are the
//! one addition to the shared refusals — see [`REALTIME_HANDSHAKE_SLOTS`].
//! `request.default_headers` is a separate feature that this face has
//! never applied.
//!
//! ## Usage
//!
//! The relay harvests `response.done` usage frames (and
//! `conversation.item.input_audio_transcription.completed` token usage)
//! from the upstream stream and emits ONE aggregated UsageEvent per
//! session (`inbound_protocol = "realtime"`), committing total tokens to
//! the rate-limit reservation like the other non-chat surfaces (#911
//! [21]).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use aibp_core::models::model::Adapter;
use aibp_obs::{AccessLog, UsageEvent};
use axum::extract::ws::{CloseFrame, Message as AxMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, Method};
use axum::response::{IntoResponse, Response};
use futures::{SinkExt, StreamExt};
use serde_json::Value;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::CloseFrame as TgCloseFrame;
use tokio_tungstenite::tungstenite::Message as TgMessage;

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;
use aibp_gateway::BridgeError;

/// Azure Realtime GA api-version (see the jobs surface twin constant).
const AZURE_REALTIME_API_VERSION: &str = "2024-10-01-preview";

/// Subprotocol item carrying the caller's API key in the browser flow.
const SUBPROTOCOL_KEY_PREFIX: &str = "openai-insecure-api-key.";

/// Header value by which a client opts into the legacy beta event shape.
const HEADER_BETA_VALUE: &str = "realtime=v1";

/// Subprotocol item by which a browser client opts into the legacy beta
/// event shape (a subprotocol token cannot contain `=`, so the header's
/// `realtime=v1` is spelled `realtime-v1` here).
const SUBPROTOCOL_BETA_ITEM: &str = "openai-beta.realtime-v1";

/// Handshake slots this surface owns, refused to `forward_client_headers`
/// on top of the shared lists.
///
/// Every other `/v1/*` face rebuilds an HTTP request; this one performs a
/// second WebSocket handshake, and these headers describe the handshake
/// the CALLER made rather than the request's content.
///
/// `sec-websocket-protocol` is the dangerous one: the documented browser
/// flow puts the caller's own AIBP key in it
/// (`openai-insecure-api-key.<key>`), so relaying it would hand the
/// provider the credential this gateway authenticates with. It also
/// selects the subprotocol the gateway echoes back to the client, which
/// is the gateway's answer to make, not the upstream's. Nothing else
/// declines it — the outbound handshake does not carry one, so a matching
/// pattern would insert the caller's list verbatim. `-extensions` is the
/// same shape and enables a compression the gateway's own codec never
/// negotiated.
///
/// `sec-websocket-key` and `-version` are listed for completeness rather
/// than because they are reachable today: the outbound request already
/// carries both, and a non-credential name already present is declined on
/// delivery. Naming them here keeps that from being the only thing
/// standing between a caller's key and the accept value computed from it.
const REALTIME_HANDSHAKE_SLOTS: &[&str] = &[
    "sec-websocket-accept",
    "sec-websocket-extensions",
    "sec-websocket-key",
    "sec-websocket-protocol",
    "sec-websocket-version",
];

/// Is `needle` one of the comma-separated items across every value of
/// `name`? Both headers are list-valued and may repeat, so a first-value
/// substring test would both miss a repeat and accept `realtime=v10`.
fn header_list_has(headers: &HeaderMap, name: &str, needle: &str) -> bool {
    headers
        .get_all(name)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|item| item.trim().eq_ignore_ascii_case(needle))
}

/// Did the caller ask for the legacy beta Realtime shape?
///
/// OpenAI's beta and GA Realtime APIs use different event vocabularies,
/// so the opt-in belongs to the client that has to parse those events —
/// not to us. We forward `openai-beta: realtime=v1` upstream only when
/// the caller sent the same opt-in, via either channel it has: the
/// header (server-side clients) or the `sec-websocket-protocol` item
/// (browser clients, which cannot set headers).
fn client_requested_beta_realtime(headers: &HeaderMap) -> bool {
    header_list_has(headers, "openai-beta", HEADER_BETA_VALUE)
        || header_list_has(headers, "sec-websocket-protocol", SUBPROTOCOL_BETA_ITEM)
}

type UpstreamDial = Result<
    (
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<aibp_gateway::upstream_dial::UpstreamStream>,
        >,
        tokio_tungstenite::tungstenite::handshake::client::Response,
    ),
    tokio_tungstenite::tungstenite::Error,
>;

/// Dial the upstream Realtime endpoint under the deployment's outbound
/// TLS trust, on the deployment's connect budget, through the
/// environment proxy that takes it (`upstream_dial`).
///
/// `connect_async` would build its own connector over the compiled-in
/// root set only, which leaves this the one upstream path that ignores
/// `upstream.tls` *and* `SSL_CERT_FILE` — a self-hosted Realtime
/// endpoint behind an enterprise CA would fail here while the same
/// provider's `/v1/chat/completions` worked.
async fn connect_upstream(
    request: tokio_tungstenite::tungstenite::handshake::client::Request,
) -> UpstreamDial {
    connect_upstream_within(
        aibp_gateway::upstream_http::config().connect_timeout,
        request,
    )
    .await
}

/// The dial itself, budget passed in so a test can use one far shorter
/// than the deployment default.
///
/// The budget covers the WHOLE dial — DNS, TCP, any proxy tunnel, TLS
/// *and* the WebSocket handshake exchange — where the HTTP routes'
/// `connect_timeout` stops at the end of TLS. tokio-tungstenite exposes
/// no seam between those phases, and the extra phase is the one that matters most here: an
/// upstream that completes TLS and then never answers the upgrade is as
/// stuck as one that never answers the SYN, and nothing downstream
/// bounds it — the session's idle deadline only starts once the socket
/// is up. Left unbounded the upgrade hangs until the kernel exhausts its
/// SYN retries, minutes after every other route would have failed.
async fn connect_upstream_within(
    budget: Option<Duration>,
    request: tokio_tungstenite::tungstenite::handshake::client::Request,
) -> UpstreamDial {
    let dial = async {
        let uri = request.uri();
        let secure = match uri.scheme_str() {
            Some("wss") => true,
            Some("ws") => false,
            _ => {
                return Err(tokio_tungstenite::tungstenite::Error::Url(
                    tokio_tungstenite::tungstenite::error::UrlError::UnsupportedUrlScheme,
                ))
            }
        };
        let host = uri
            .host()
            .ok_or(tokio_tungstenite::tungstenite::Error::Url(
                tokio_tungstenite::tungstenite::error::UrlError::NoHostName,
            ))?;
        let port = uri.port_u16().unwrap_or(if secure { 443 } else { 80 });
        let stream = aibp_gateway::upstream_dial::connect(host, port, secure).await?;
        let connector = tokio_tungstenite::Connector::Rustls(
            aibp_gateway::upstream_tls::rustls_client_config(),
        );
        tokio_tungstenite::client_async_tls_with_config(request, stream, None, Some(connector))
            .await
    };
    let Some(budget) = budget else {
        return dial.await;
    };
    tokio::time::timeout(budget, dial)
        .await
        .unwrap_or_else(|_| {
            Err(tokio_tungstenite::tungstenite::Error::Io(
                std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("upstream connect exceeded upstream.connect_timeout ({budget:?})"),
                ),
            ))
        })
}

pub(crate) async fn realtime(
    State(state): State<ProxyState>,
    method: Method,
    Query(params): Query<HashMap<String, String>>,
    headers: HeaderMap,
    mut client: ClientContext,
    ws: Result<WebSocketUpgrade, axum::extract::ws::rejection::WebSocketUpgradeRejection>,
) -> Response {
    let request_id = client.request_id.clone();
    let started = Instant::now();

    // A non-WebSocket request (plain GET, malformed upgrade headers, a
    // connection that cannot upgrade, or a HEAD — `get()` serves HEAD
    // too) used to get axum's bare rejection — no access log, no metrics,
    // no usage event, no envelope; the same silent class #863/#880/#884
    // collected (#885). Map it into this endpoint's normal error arm,
    // keeping axum's own status classification (400 / 426 / 405) and its
    // per-variant diagnostic.
    //
    // Auth runs here rather than through the extractor (the browser flow
    // carries the credential in a subprotocol item), so a failure between
    // auth and dispatch must hand the resolved key back for attribution —
    // pre-#932 those errors were emitted as if anonymous.
    //
    // One snapshot for the whole pre-upgrade phase (#941): `prepare`
    // resolves the model against it and the rejection arm below reports
    // through it, so a refused upgrade cannot straddle two config
    // generations. The detached session's terminal emit deliberately reads
    // a fresh one — it can run for minutes.
    let snapshot = state.snapshot.load();
    let outcome = match ws {
        Ok(ws) => match authenticate(&state, &headers, &client).await {
            Ok(auth) => {
                // Every other family gets `client.jwt` published by the
                // auth extractor; do the same here so the session clone
                // and the error emits below attribute the JWT identity.
                client.jwt = auth.jwt.clone();
                prepare(&state, &snapshot, &params, &headers, &client, auth.clone())
                    .await
                    .map(|prep| (ws, prep))
                    .map_err(|err| (Some(auth), err))
            }
            Err(err) => Err((None, err)),
        },
        Err(rejection) => Err((
            None,
            crate::error::ProxyError::WebSocketUpgradeRequired {
                status: rejection.status(),
                detail: rejection.body_text(),
            },
        )),
    };

    match outcome {
        Ok((ws, prep)) => {
            let state2 = state.clone();
            let client2 = client.clone();
            // `on_upgrade` runs the session on a detached task, so the
            // request span has to be attached to the future rather than
            // inherited — without it the session's guardrail checks log
            // without a `request_id` (AIBP-Cloud#1060).
            let span = tracing::Span::current();
            // The session is in flight for the drain exactly like a
            // streaming response, so a shutdown waits for it. Taken here,
            // while the request's own guard is still held, and released
            // only after `run_session` has emitted the session's
            // UsageEvent, so the usage sender cannot stop between the two.
            let in_flight = crate::DrainGuard::new(state.livez.clone());
            ws.protocols(["realtime"]).on_upgrade(move |socket| {
                use tracing::Instrument as _;
                async move {
                    run_session(state2, prep, socket, client2, request_id, started).await;
                    drop(in_flight);
                }
                .instrument(span)
            })
        }
        Err((auth, err)) => {
            let status = err.status().as_u16();
            let api_key_id = auth.as_ref().map(|a| a.entry.id.as_str());
            emit_access_log(
                &method,
                status,
                started.elapsed(),
                &request_id,
                api_key_id,
                None,
                Some(&err),
                None,
            );
            // Count the refusal like every other pre-dispatch rejection
            // (unresolved labels, same as `reject_before_dispatch`) — logs
            // and the request-rate metrics must not disagree about whether
            // these requests exist. Authentication may not have run, so the
            // caller is attributed only when a key was resolved (#932).
            crate::request_metrics::record(
                &state,
                "/v1/realtime",
                match auth.as_ref() {
                    Some(a) => crate::request_metrics::Caller::new(a),
                    None => crate::request_metrics::Caller::unattributed(None),
                },
                crate::request_metrics::Upstream {
                    model: crate::usage_attr::UNRESOLVED_MODEL_LABEL,
                    ..Default::default()
                },
                status,
                started.elapsed(),
            );
            crate::usage_attr::emit_error_usage_event(
                &state,
                &snapshot,
                crate::operation::REALTIME,
                "realtime",
                &request_id,
                params.get("model").map(String::as_str).unwrap_or(""),
                api_key_id.unwrap_or(""),
                status,
                crate::usage_attr::EventError::of(&err),
                err.is_guardrail_block(),
                &client,
                // Refused before the handshake, so no chain was ever
                // resolved: none applied, and none can have enforced
                // anything — nor scored anything, nor been bypassed.
                Vec::new(),
                Vec::new(),
                Vec::new(),
                String::new(),
            );
            err.into_response()
        }
    }
}

/// Everything resolved before the upgrade is accepted.
struct Prepared {
    auth: AuthenticatedKey,
    model_entry: std::sync::Arc<aibp_core::ResourceEntry<aibp_core::Model>>,
    pk_id: String,
    upstream_request: tokio_tungstenite::tungstenite::handshake::client::Request,
    reservation: aibp_ratelimit::MultiReservation,
    requested_model: String,
    /// Provider-side model id the upstream session was opened with. Only
    /// [`restamp_session_model_in`] reads it — see there for why.
    upstream_model: String,
    provider_label: String,
}

async fn prepare(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    params: &HashMap<String, String>,
    headers: &HeaderMap,
    client: &ClientContext,
    auth: AuthenticatedKey,
) -> Result<Prepared, ProxyError> {
    let beta_realtime = client_requested_beta_realtime(headers);
    let requested_model = params
        .get("model")
        .map(String::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if requested_model.is_empty() {
        return Err(ProxyError::InvalidRequest(
            "`model` query parameter is required on /v1/realtime".into(),
        ));
    }

    let model_entry = crate::model_resolve::resolve_model(snapshot, &requested_model)
        .ok_or_else(|| ProxyError::ModelNotFound(requested_model.to_string()))?;
    if !auth.key().can_access(snapshot, &requested_model) {
        return Err(ProxyError::ModelForbidden(requested_model.to_string()));
    }
    let model = &model_entry.value;
    if model.is_routing() || model.is_ensemble() || model.is_semantic() {
        return Err(ProxyError::InvalidRequest(format!(
            "model {requested_model:?} is a virtual router; /v1/realtime requires a direct model"
        )));
    }
    crate::dispatch::check_ip_access(model, &client.source_ip)?;

    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    let secret = crate::dispatch::require_api_key(&pk_entry.value, model)?.to_string();
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();

    // The ProviderKey's `request.forward_client_headers`, resolved against
    // the caller's own handshake. This face builds its upstream request by
    // hand instead of through the shared bridge pipeline, which is exactly
    // where a per-request mechanism goes silently missing — an operator
    // who declared that this upstream reads the caller's credential got it
    // on every other `/v1/*` endpoint and not here.
    let mut forwarded = aibp_gateway::ForwardedClientHeaders::resolve(
        &aibp_gateway::UpstreamHeaderContext::from_overrides(pk_entry.value.request.as_ref())
            .with_client_headers(headers)
            .with_surface_blocked(REALTIME_HANDSHAKE_SLOTS),
    );
    // The WebSocket client renders the handshake as text and refuses a
    // header value it cannot read as a string, failing the whole upstream
    // connection. Dropping the entry keeps a caller who sent one obs-text
    // byte from being unable to open a session at all — on every other
    // face the same header is forwarded byte-for-byte.
    let dropped = forwarded.drop_non_ascii_values();
    if dropped > 0 {
        tracing::debug!(
            dropped,
            "forwarded client headers with non-ASCII values are not sent on a realtime handshake"
        );
    }

    let mut upstream_request = match pk_entry.value.adapter {
        Some(Adapter::Openai) => {
            let base = crate::dispatch::resolve_base_url(&pk_entry.value)?;
            let url = crate::dispatch::build_openai_url(&base, "/realtime");
            let url = format!(
                "{}?model={}",
                to_ws_scheme(&url)?,
                urlencode(&upstream_model)
            );
            let mut req = url.into_client_request().map_err(|e| {
                ProxyError::InvalidRequest(format!("invalid upstream realtime URL: {e}"))
            })?;
            req.headers_mut().insert(
                "authorization",
                format!("Bearer {secret}").parse().map_err(|_| {
                    ProxyError::InvalidRequest("provider secret is not header-safe".into())
                })?,
            );
            // Only when the CALLER opted into the legacy beta shape.
            // OpenAI's GA `/v1/realtime` rejects the header outright
            // (`beta_api_shape_disabled`) and closes the session, so
            // sending it unconditionally broke every GA connection.
            // LiteLLM parity (OpenAIRealtime._get_additional_headers):
            // forward it iff the client asked for it.
            if beta_realtime {
                req.headers_mut()
                    .insert("openai-beta", "realtime=v1".parse().unwrap());
            }
            req
        }
        Some(Adapter::AzureOpenai) => {
            let base = pk_entry
                .value
                .api_base
                .as_deref()
                .map(str::trim)
                .filter(|b| !b.is_empty())
                .ok_or_else(|| {
                    ProxyError::InvalidRequest(format!(
                        "azure provider_key {:?} has no api_base",
                        pk_entry.value.display_name
                    ))
                })?
                .trim_end_matches('/')
                .to_string();
            let url = format!(
                "{}/openai/realtime?api-version={AZURE_REALTIME_API_VERSION}&deployment={}",
                to_ws_scheme(&base)?,
                urlencode(&upstream_model)
            );
            let mut req = url.into_client_request().map_err(|e| {
                ProxyError::InvalidRequest(format!("invalid upstream realtime URL: {e}"))
            })?;
            req.headers_mut().insert(
                "api-key",
                secret.parse().map_err(|_| {
                    ProxyError::InvalidRequest("provider secret is not header-safe".into())
                })?,
            );
            req
        }
        _ => {
            return Err(ProxyError::InvalidRequest(format!(
                "model {requested_model:?} uses provider {:?} which does not speak the OpenAI \
                 Realtime protocol; /v1/realtime supports OpenAI-compatible and Azure OpenAI \
                 providers",
                pk_entry.value.provider
            )));
        }
    };
    // AFTER the per-adapter build, which is what lets a credential slot
    // the operator named displace the ProviderKey's own — the ordering
    // `apply` documents and every other face follows. It leaves any other
    // header the arms above set alone: those select how the exchange
    // works, not who it is from.
    forwarded.apply(upstream_request.headers_mut());

    let reservation = crate::quota::enforce(
        state,
        snapshot,
        &auth,
        Some(&crate::quota::ModelRateLimit::from_model(
            &model_entry.value.display_name,
            &model_entry.id,
            &model_entry.value,
        )),
    )
    .await?;
    crate::budget::gate(state, snapshot).check_provider_key(&pk_entry.id)?;

    let provider_label = model.provider.clone().unwrap_or_default();
    Ok(Prepared {
        auth,
        pk_id: pk_entry.id.to_string(),
        model_entry,
        upstream_request,
        reservation,
        requested_model,
        upstream_model,
        provider_label,
    })
}

/// Header credential (`x-aibp-api-key` / `Authorization` / `x-api-key`,
/// see [`crate::auth::header_credential`]) first, then the browser
/// subprotocol credential.
async fn authenticate(
    state: &ProxyState,
    headers: &HeaderMap,
    client: &ClientContext,
) -> Result<AuthenticatedKey, ProxyError> {
    // `/v1/realtime` is a WebSocket upgrade, so there are no request parts
    // to read here — the resolved client context carries the same two
    // identifying fields the HTTP extractor puts on a denial.
    let ctx = crate::auth::DenialContext {
        method: "GET",
        path: "/v1/realtime",
        request_id: &client.request_id,
        source_ip: crate::auth::LazySourceIp::Ready(&client.source_ip),
    };
    if let Some(token) = crate::auth::header_credential(headers) {
        return crate::auth::authenticate_token(state, &token?, ctx).await;
    }
    // List-valued and splittable across repeated fields, like the beta
    // opt-in above: reading only the first field 401s a caller whose
    // credential rides a later one.
    for proto in headers.get_all("sec-websocket-protocol").iter() {
        let Ok(s) = proto.to_str() else { continue };
        for item in s.split(',') {
            if let Some(token) = item.trim().strip_prefix(SUBPROTOCOL_KEY_PREFIX) {
                if !token.is_empty() {
                    return crate::auth::authenticate_token(state, token, ctx).await;
                }
            }
        }
    }
    Err(ProxyError::MissingAuth(crate::auth::AUTHORIZATION_LABEL))
}

fn to_ws_scheme(url: &str) -> Result<String, ProxyError> {
    if let Some(rest) = url.strip_prefix("https://") {
        Ok(format!("wss://{rest}"))
    } else if let Some(rest) = url.strip_prefix("http://") {
        Ok(format!("ws://{rest}"))
    } else if url.starts_with("ws://") || url.starts_with("wss://") {
        Ok(url.to_string())
    } else {
        Err(ProxyError::InvalidRequest(format!(
            "api_base {url:?} has no http(s) scheme"
        )))
    }
}

fn urlencode(s: &str) -> String {
    // Conservative percent-encoding for the query-value position.
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Restamp `session.model` on its way DOWN to the client.
///
/// `session.created` and `session.updated` are the only Realtime server
/// events that name a model, and they name the one the provider is running —
/// so a caller who connected with a gateway alias was told a different name
/// than the one they addressed. That is the `model_echo` contract, applied on
/// this surface (#1088).
///
/// A frame that names no model, or that the splice scanner refuses, is
/// returned unchanged.
fn restamp_session_model_out(text: String, client_facing_model: &str) -> String {
    splice_or_keep(text, |bytes| {
        crate::model_echo::restamp_json_bytes(
            bytes,
            client_facing_model,
            crate::model_echo::realtime_session_model,
        )
    })
}

/// Translate `session.model` back on its way UP to the provider.
///
/// The mirror of [`restamp_session_model_out`], and it exists because of it.
/// Realtime clients routinely take the `session` object the gateway just
/// handed them, change one field and send the whole thing back as
/// `session.update` — which now carries the gateway's alias where it used to
/// carry the provider's own id. Only that alias is translated; a client that
/// names anything else reaches the provider with its own words, and gets the
/// provider's own answer about it.
///
/// Forwarding those other values verbatim is what this relay has always
/// done, and this function does not change it — but note what it is and is
/// not. The upstream session's model is fixed by the connect-time query
/// parameter, and the Realtime protocol documents `model` as one of the two
/// fields `session.update` cannot change, so a provider that follows the
/// spec ignores whatever a client puts there. That is the PROVIDER's
/// guarantee, not one the gateway enforces: against a permissive
/// OpenAI-compatible server that did honour it, a caller could name a model
/// the gateway attributed nothing to. Pre-existing either way, and out of
/// scope here — do not read the passthrough as a check.
fn restamp_session_model_in(
    text: String,
    client_facing_model: &str,
    upstream_model: &str,
) -> String {
    splice_or_keep(text, |bytes| {
        crate::model_echo::splice_model_value(
            bytes,
            crate::model_echo::realtime_session_model,
            |named| (named == client_facing_model).then(|| upstream_model.to_string()),
        )
    })
}

/// Run a splice over one WebSocket text frame, keeping the original string
/// whenever there is nothing to rewrite.
///
/// The fast path matters: every audio delta is a text frame, and only two
/// event types in the protocol carry a session at all.
///
/// It tests for a backslash as well as for the literal key, and that second
/// condition is what makes it safe rather than merely quick. JSON lets a key
/// be spelled with escapes, so `session` can also arrive as
/// `\u0073ession` — the splice walker decodes keys and would match it, but a
/// fast path looking only for the literal spelling would have skipped the
/// frame before the walker ever saw it. An escape needs a backslash, so a
/// frame carrying neither cannot name `session` at all, and skipping it is
/// sound. (An audio delta is base64, which has no backslash, so the cheap
/// case stays cheap.)
fn splice_or_keep(text: String, splice: impl FnOnce(&[u8]) -> Option<Vec<u8>>) -> String {
    if !text.contains("\"session\"") && !text.contains('\\') {
        return text;
    }
    match splice(text.as_bytes()).map(String::from_utf8) {
        Some(Ok(rewritten)) => rewritten,
        _ => text,
    }
}

/// Accumulated session usage harvested from upstream frames.
#[derive(Default)]
struct SessionUsage {
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    responses: u32,
    /// Summed across the session's usage frames, `None` where none
    /// reported the modality.
    modality: aibp_gateway::ModalityTokens,
    /// The upstream's own `total_tokens` across the usage frames.
    upstream_total: crate::usage_attr::ReportedTotalSum,
}

impl SessionUsage {
    fn absorb(&mut self, text: &str) {
        // Fast path: only parse frames that can carry usage.
        if !text.contains("\"response.done\"")
            && !text.contains("\"conversation.item.input_audio_transcription.completed\"")
        {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(text) else {
            return;
        };
        match v.get("type").and_then(Value::as_str) {
            Some("response.done") => {
                let usage = &v["response"]["usage"];
                let input = usage["input_tokens"].as_u64().unwrap_or(0);
                let output = usage["output_tokens"].as_u64().unwrap_or(0);
                self.input_tokens += input;
                self.output_tokens += output;
                self.upstream_total.add(usage, input + output > 0);
                self.cached_tokens += usage["input_token_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(0);
                self.modality = self.modality.saturating_add(
                    &aibp_gateway::ModalityTokens::from_openai_details(
                        usage.get("input_token_details"),
                        usage.get("output_token_details"),
                    ),
                );
                self.responses += 1;
            }
            Some("conversation.item.input_audio_transcription.completed") => {
                // Transcription-intent sessions bill via this frame
                // (LiteLLM `_capture_transcription_usage`).
                let usage = &v["usage"];
                if usage.get("type").and_then(Value::as_str) == Some("tokens") {
                    let input = usage["input_tokens"].as_u64().unwrap_or(0);
                    let output = usage["output_tokens"].as_u64().unwrap_or(0);
                    self.input_tokens += input;
                    self.output_tokens += output;
                    self.upstream_total.add(usage, input + output > 0);
                    self.modality = self.modality.saturating_add(
                        &aibp_gateway::ModalityTokens::from_openai_details(
                            usage.get("input_token_details"),
                            None,
                        ),
                    );
                    self.responses += 1;
                }
            }
            _ => {}
        }
    }
}

async fn run_session(
    state: ProxyState,
    prep: Prepared,
    client_ws: WebSocket,
    client: ClientContext,
    request_id: String,
    started: Instant,
) {
    let Prepared {
        auth,
        model_entry,
        pk_id,
        upstream_request,
        reservation,
        requested_model,
        upstream_model,
        provider_label,
    } = prep;

    let guardrail_ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
