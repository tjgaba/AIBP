//! First-class OpenAI-compatible **Files / Batches / Fine-tuning** surface
//! (#720, AIBP-Cloud#873 §⑤).
//!
//! Before this module the only way to reach these provider APIs was the
//! opaque `/passthrough/:provider/*` tunnel — no unified id routing, no
//! token/cost attribution. These handlers expose the standard OpenAI
//! routes and solve the one problem the raw tunnel can't: **routing a
//! request whose body carries no `model`** (a batch create references a
//! previously-uploaded file id; the models are inside the JSONL lines).
//!
//! ## Routing (LiteLLM-baseline mechanism)
//!
//! Following LiteLLM's file-id encoding scheme
//! (`litellm/proxy/openai_files_endpoints/common_utils.py`), a file
//! uploaded through the gateway names its routing Model once (multipart
//! `model` field, `?model=` query, or `x-aibp-model` header); the file id
//! returned to the caller is re-encoded to embed that Model. Every later
//! call that references the id (batch create, file retrieve/delete/content,
//! fine-tuning `training_file`) decodes the id and routes automatically —
//! no per-call provider hint needed. Precedence per call, matching
//! LiteLLM's scenario order: **id-embedded model → explicit
//! body/query/header model → first accessible OpenAI-compatible model**.
//!
//! Ids minted by the gateway look like `aibp-<base64url>`; raw provider
//! ids are still accepted (routing falls back to the explicit/default
//! model), mirroring LiteLLM's tolerance on list/retrieve flows.
//!
//! ## Provider coverage
//!
//! v1 targets adapter `openai` (any OpenAI-compatible `api_base`,
//! including DeepSeek/xAI-style vendors) and `azure-openai`
//! (resource-scoped `/openai/*` routes + `api-key` header). Vertex
//! (GCS-staged) / Bedrock (S3-staged) / Anthropic native
//! `/v1/messages/batches` are different wire+storage flows — tracked
//! separately, rejected here with a clear 400.
//!
//! ## Usage / cost attribution
//!
//! Management calls emit zero-token UsageEvents (parity with
//! `/passthrough`, #699). When a **batch retrieve** first observes
//! `status == "completed"`, the gateway downloads the output JSONL once
//! (per-process dedup + a deterministic UUIDv5 `request_id` derived
//! from the batch identity — the telemetry contract requires a UUID),
//! aggregates per-line `usage`, and
//! emits real token counts grouped by the provider-billed model —
//! LiteLLM's `_handle_completed_batch` equivalent
//! (`litellm/batches/batch_utils.py`).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aibp_core::models::model::Adapter;
use aibp_core::resource::ResourceEntry;
use aibp_core::{Model, ProviderKey};
use aibp_obs::{AccessLog, UsageEvent};
use axum::body::Body;
use axum::extract::{Multipart, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use bytes::Bytes;
use serde_json::Value;

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::reject::AibpPath;
use crate::state::ProxyState;

/// Marker prefix for gateway-minted routed ids.
const ROUTED_ID_PREFIX: &str = "aibp-";

/// Azure OpenAI data-plane API version used for the resource-scoped
/// jobs routes (`/openai/files`, `/openai/batches`,
/// `/openai/fine_tuning/jobs`). Latest GA at authoring time; callers
/// can override per request via an explicit `api-version` query
/// parameter. Mirrors `AzureUpstreamRef::DEFAULT_API_VERSION` in
/// aibp-provider-azure-openai (kept as a local const — this crate
/// does not depend on the provider crates).
const AZURE_JOBS_API_VERSION: &str = "2024-10-21";

/// Timeout for the background output-file download of the batch cost
/// attribution task. Deliberately generous — completed batch output
/// files can be large, and the task runs detached from any caller.
const BATCH_ATTRIBUTION_TIMEOUT: Duration = Duration::from_secs(120);

// ─────────────────────────── id codec ───────────────────────────

/// Encode a provider-issued id + its routing Model into a gateway id:
/// `aibp-<base64url_nopad("<raw>;model,<display_name>")>`.
pub(crate) fn encode_routed_id(raw: &str, model: &str) -> String {
    format!(
        "{ROUTED_ID_PREFIX}{}",
        URL_SAFE_NO_PAD.encode(format!("{raw};model,{model}"))
    )
}

/// Decode a gateway-minted id back to `(raw_provider_id, model)`.
/// Returns `None` for anything that isn't a well-formed gateway id —
/// callers treat those as raw provider ids (LiteLLM parity).
pub(crate) fn decode_routed_id(id: &str) -> Option<(String, String)> {
    let b64 = id.strip_prefix(ROUTED_ID_PREFIX)?;
    let bytes = URL_SAFE_NO_PAD.decode(b64).ok()?;
    let s = String::from_utf8(bytes).ok()?;
    // rsplit: a model display name cannot contain the separator without
    // making the encode ambiguous; raw provider ids never do.
    let (raw, model) = s.rsplit_once(";model,")?;
    if raw.is_empty() || model.is_empty() {
        return None;
    }
    Some((raw.to_string(), model.to_string()))
}

/// Charset guard for ids interpolated into upstream URL paths. A decoded
/// (attacker-suppliable) id must never smuggle path separators or query
/// metacharacters into the upstream URL. `pub(crate)`: the videos
/// surface applies the same guard to decoded upstream task ids.
pub(crate) fn require_safe_upstream_id(raw: &str) -> Result<(), ProxyError> {
    let ok = !raw.is_empty()
        && raw.len() <= 256
        // `.` / `..` are valid under the charset but are path-segment
        // aliases some upstream routers normalise — never forward them.
        && raw != "."
        && raw != ".."
        && raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'));
    if ok {
        Ok(())
    } else {
        Err(ProxyError::InvalidRequest(format!(
            "malformed resource id {raw:?}"
        )))
    }
}

// ──────────────────────── target resolution ────────────────────────

/// The Model + ProviderKey a jobs request routes through.
pub(crate) struct JobTarget {
    pub model_entry: Arc<ResourceEntry<Model>>,
    pub pk_entry: Arc<ResourceEntry<ProviderKey>>,
    pub secret: String,
    pub adapter: Adapter,
    /// The ProviderKey's rendered `default_headers`, resolved once when the
    /// target is resolved so every round-trip on this surface (upload,
    /// poll, download) sends the same set (AIBP-Cloud#1112).
    pub extra_headers: Vec<(axum::http::HeaderName, axum::http::HeaderValue)>,
    /// The client headers this ProviderKey's `forward_client_headers`
    /// admits, resolved from the same inbound request and reused on the
    /// same round-trips (AIBP-Cloud#1167). Kept beside `extra_headers`
    /// because it OVERWRITES its slots while `extra_headers` merges with
    /// skip-if-present — a forwarded credential is meant to displace the
    /// gateway's own.
    forwarded_client: aibp_gateway::ForwardedClientHeaders,
}

impl JobTarget {
    fn display_name(&self) -> &str {
        &self.model_entry.value.display_name
    }
    fn provider_label(&self) -> &str {
        self.model_entry.value.provider.as_deref().unwrap_or("")
    }
}

fn supported_adapter(pk: &ProviderKey) -> Option<Adapter> {
    match pk.adapter {
        Some(Adapter::Openai) => Some(Adapter::Openai),
        Some(Adapter::AzureOpenai) => Some(Adapter::AzureOpenai),
        _ => None,
    }
}

/// Explicit routing hint from `?model=` / `x-aibp-model` header.
fn explicit_model(params: &HashMap<String, String>, headers: &HeaderMap) -> Option<String> {
    if let Some(m) = params.get("model").filter(|m| !m.trim().is_empty()) {
        return Some(m.trim().to_string());
    }
    headers
        .get("x-aibp-model")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(str::to_string)
}

/// Resolve the routing target for a jobs request.
///
/// `wanted = None` falls back to the first non-routing Model the key can
/// access whose ProviderKey uses a supported adapter (LiteLLM's
/// `custom_llm_provider="openai"` default). Deterministic operation
/// should pass an explicit model — documented in the proxy docs.
pub(crate) fn resolve_target(
    snapshot: &aibp_core::AibpSnapshot,
    auth: &AuthenticatedKey,
    wanted: Option<&str>,
    client_ctx: &ClientContext,
) -> Result<JobTarget, ProxyError> {
    let model_entry = match wanted {
        Some(name) => {
            let entry = crate::model_resolve::resolve_model(snapshot, name)
                .ok_or_else(|| ProxyError::ModelNotFound(name.to_string()))?;
            if !auth.key().can_access(snapshot, name) {
                return Err(ProxyError::ModelForbidden(name.to_string()));
            }
            let m = &entry.value;
            if m.is_routing() || m.is_ensemble() || m.is_semantic() {
                return Err(ProxyError::InvalidRequest(format!(
                    "model {name:?} is a virtual router; files/batches/fine-tuning \
                     requests must route to a direct model"
                )));
            }
            entry
        }
        None => snapshot
            .models
            .entries()
            .into_iter()
            .find(|e| {
                let m = &e.value;
                !m.is_routing()
                    && !m.is_ensemble()
                    && !m.is_semantic()
                    && !m.display_name.contains('*')
                    && auth.key().can_access(snapshot, &m.display_name)
                    && m.provider_key_id
                        .as_deref()
                        .and_then(|id| snapshot.provider_keys.get_by_id(id))
                        .is_some_and(|pk| supported_adapter(&pk.value).is_some())
            })
            .ok_or_else(|| {
                ProxyError::InvalidRequest(
                    "no model specified and no accessible OpenAI-compatible model found; \
                     pass `model` (query/header/form field) to select the routing model"
                        .into(),
                )
            })?,
    };

    let model = &model_entry.value;
    crate::dispatch::check_ip_access(model, &client_ctx.source_ip)?;

    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    let adapter = supported_adapter(&pk_entry.value).ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} uses provider {:?} which is not supported on the \
             files/batches/fine-tuning surface yet (supported: OpenAI-compatible, \
             Azure OpenAI)",
            model.display_name, pk_entry.value.provider
        ))
    })?;
    let secret = crate::dispatch::require_api_key(&pk_entry.value, model)?.to_string();

    let header_ctx = crate::dispatch::upstream_header_ctx(
        &pk_entry.value,
        &pk_entry.id,
        model,
        &model_entry.id,
        client_ctx,
    );
    let forwarded_client = aibp_gateway::ForwardedClientHeaders::resolve(&header_ctx);
    let extra_headers = aibp_gateway::resolve_default_headers(&header_ctx);
    Ok(JobTarget {
        model_entry,
        pk_entry,
        secret,
        adapter,
        extra_headers,
        forwarded_client,
    })
}

// ──────────────────────── upstream plumbing ────────────────────────

/// Build the upstream URL for a jobs path (`path` starts with `/`,
/// version-independent, e.g. `/files` or `/batches/<id>/cancel`).
///
/// `query` is the pre-filtered client query string to forward (routing
/// hints already removed).
fn upstream_url(target: &JobTarget, path: &str, query: &str) -> Result<String, ProxyError> {
    match target.adapter {
        Adapter::Openai => {
            let base = crate::dispatch::resolve_base_url(&target.pk_entry.value)?;
            let url = crate::dispatch::build_openai_url(&base, path);
            if query.is_empty() {
                Ok(url)
            } else {
                Ok(format!("{url}?{query}"))
            }
        }
        Adapter::AzureOpenai => {
            // Resource-scoped Azure route: {base}/openai{path}?api-version=…
            // (files/batches/fine-tuning are not deployment-scoped).
            let base = target
                .pk_entry
                .value
                .api_base
                .as_deref()
                .map(str::trim)
                .filter(|b| !b.is_empty())
                .ok_or_else(|| {
                    ProxyError::InvalidRequest(format!(
                        "azure provider_key {:?} has no api_base",
                        target.pk_entry.value.display_name
                    ))
                })?
                .trim_end_matches('/')
                .to_string();
            let mut url = format!("{base}/openai{path}");
            let has_api_version = query
                .split('&')
                .any(|pair| pair.split('=').next() == Some("api-version"));
            if query.is_empty() {
                url = format!("{url}?api-version={AZURE_JOBS_API_VERSION}");
            } else if has_api_version {
                url = format!("{url}?{query}");
            } else {
                url = format!("{url}?{query}&api-version={AZURE_JOBS_API_VERSION}");
            }
            Ok(url)
        }
        // resolve_target only admits the two adapters above.
        _ => unreachable!("unsupported adapter reached upstream_url"),
    }
}

/// Client query pairs forwarded upstream — routing hints are gateway-only.
fn forwardable_query(raw_query: Option<&str>) -> String {
    raw_query
        .unwrap_or("")
        .split('&')
        .filter(|pair| {
            let key = pair.split('=').next().unwrap_or("");
            !pair.is_empty() && key != "model" && key != "provider"
        })
        .collect::<Vec<_>>()
        .join("&")
}

enum UpstreamBody {
    Empty,
    Json(Bytes),
    Multipart(reqwest::multipart::Form),
}

/// Send one upstream request with per-adapter auth, the model's E2E
/// timeout, and cooldown accounting on transport failures (parity with
/// `/passthrough`, #701).
async fn send_upstream(
    state: &ProxyState,
    target: &JobTarget,
    method: Method,
    url: &str,
    body: UpstreamBody,
    request_id: &str,
) -> Result<(StatusCode, HeaderMap, Bytes), ProxyError> {
    let client =
        crate::http_client::client_for(target.pk_entry.value.upstream_connection().as_ref());
    let mut builder = client.request(
        reqwest::Method::from_bytes(method.as_str().as_bytes())
            .map_err(|_| ProxyError::InvalidRequest("unsupported method".into()))?,
        url,
    );

    // Gateway-owned headers go into the map first; the operator / client set
    // is merged on top and skips any name already there.
    // `RequestBuilder::header` APPENDS on a repeat name, so building the map
    // is what keeps a colliding operator header from putting two values of
    // e.g. `x-aibp-request-id` on the wire.
    let mut headers = HeaderMap::new();
    let (auth_name, auth_value) = match target.adapter {
        Adapter::AzureOpenai => (
            axum::http::HeaderName::from_static("api-key"),
            target.secret.clone(),
        ),
        _ => (header::AUTHORIZATION, format!("Bearer {}", target.secret)),
    };
    if let Ok(v) = axum::http::HeaderValue::from_str(&auth_value) {
        headers.insert(auth_name, v);
    }
    if let Ok(v) = axum::http::HeaderValue::from_str(request_id) {
        headers.insert(axum::http::HeaderName::from_static("x-aibp-request-id"), v);
    }
    for (name, value) in &target.extra_headers {
        if !headers.contains_key(name) {
            headers.insert(name.clone(), value.clone());
        }
    }
    // Last, and overwriting: an operator who forwards the caller's own
    // credential into the slot the gateway just filled is choosing it over
    // the gateway's, and the upstream must receive exactly one.
    target.forwarded_client.apply(&mut headers);

    builder = builder.headers(headers);

    builder = match body {
        UpstreamBody::Empty => builder,
        UpstreamBody::Json(bytes) => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(bytes),
        UpstreamBody::Multipart(form) => builder.multipart(form),
    };

    if let Some(d) =
        crate::routing::effective_timeouts(&target.model_entry.value, None, state.default_timeouts)
            .request
    {
        builder = builder.timeout(d);
    }

    crate::attribution::note_upstream_wait_begin();
    let sent = builder.send().await;
    if sent.is_err() {
        crate::attribution::note_upstream_wait_end(false);
    }
    let note_deployment = |status: u16| {
        crate::attempt::RoutingTelemetry::record_deployment(state, &target.model_entry.id, status)
    };
    let resp = sent
        .map_err(|e| {
            let err =
                aibp_gateway::BridgeError::Transport(aibp_gateway::transport_error_message(&e));
            note_deployment(err.http_status());
            crate::cooldown::note_failure(
                &state.runtime_status,
                &target.model_entry.id,
                target.model_entry.value.cooldown.as_ref(),
                err,
            )
        })
        .map_err(ProxyError::Bridge)?;

    let status = resp.status();
    let headers = resp.headers().clone();
    aibp_gateway::note_upstream_response(&headers);
    let bytes = resp.bytes().await;
    crate::attribution::note_upstream_wait_end(bytes.is_ok());
    let bytes = bytes
        .map_err(|e| {
            let err = aibp_gateway::BridgeError::UpstreamDecode(e.to_string());
            note_deployment(err.http_status());
            crate::cooldown::note_failure(
                &state.runtime_status,
                &target.model_entry.id,
                target.model_entry.value.cooldown.as_ref(),
                err,
            )
        })
        .map_err(ProxyError::Bridge)?;
    note_deployment(status.as_u16());

    Ok((
        StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
        headers,
        bytes,
    ))
}

/// Run the resolved input-guardrail chain over an opaque blob (whole-body
/// text scan — the `/passthrough` precedent from #911 [6]).
#[allow(clippy::too_many_arguments)]
async fn scan_input_blob(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    target: &JobTarget,
    blob: &[u8],
    monitor_hits: &mut Vec<aibp_core::GuardrailMonitorHit>,
    // Accumulated rather than handed back as one handle: the input and
    // output scans resolve their own chain, so a request can produce two
    // audit logs (AIBP-Cloud#1330 / #1024).
    enforced_hits: &mut Vec<aibp_core::GuardrailEnforcedHit>,
    scores: &mut Vec<aibp_core::GuardrailScore>,
    // The request's fail-open bypass tag, accumulated the same way and
    // for the same reason. First one sticks, matching the chain folds.
    bypass: &mut String,
    // The applied set. Both scans resolve the same context, so the first
    // non-empty chain's set is the request's.
    applied: &mut Vec<aibp_core::AppliedGuardrail>,
) -> Result<(), ProxyError> {
    let ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &target.model_entry.id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let chain = state.guardrail_index.resolve(&ctx);
    if chain.is_empty() {
        return Ok(());
    }
    if applied.is_empty() {
        *applied = chain.applied().to_vec();
    }
    let text = String::from_utf8_lossy(blob);
    let chat = aibp_gateway::ChatFormat::new(
        target.display_name(),
        vec![aibp_gateway::ChatMessage::user(text.into_owned())],
    );
    let (verdict, hits) =
        aibp_guardrails::Guardrail::check_input_unmaskable_observed(&chain, &chat).await;
    monitor_hits.extend(hits);
    // Drained BEFORE the block branch: a `blocked` hit is exactly the one
    // that leaves through `Err`, and the caller's `?` would drop it.
    enforced_hits.extend(chain.enforced_hits());
    scores.extend(chain.scores());
    if bypass.is_empty() {
        if let Some(reason) = chain.bypass_reason() {
            *bypass = reason;
        }
    }
    if let aibp_guardrails::GuardrailVerdict::Block {
        reason,
        guardrail_name,
        unavailable,
    } = verdict
    {
        tracing::warn!(
            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
            guardrail_hook = "input",
            model = %target.display_name(),
            reason = %reason,
            "guardrail blocked jobs request",
        );
        return Err(crate::error::guardrail_block_error(
            "request",
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        ));
    }
    Ok(())
}

/// Run the resolved output-guardrail chain over an upstream body, as one
/// synthetic assistant turn. The body is decoded best-effort and relayed
/// as the provider sent it.
#[allow(clippy::too_many_arguments)]
async fn scan_output_blob(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    target: &JobTarget,
    blob: &[u8],
    monitor_hits: &mut Vec<aibp_core::GuardrailMonitorHit>,
    // Accumulated rather than handed back as one handle: the input and
    // output scans resolve their own chain, so a request can produce two
    // audit logs (AIBP-Cloud#1330 / #1024).
    enforced_hits: &mut Vec<aibp_core::GuardrailEnforcedHit>,
    scores: &mut Vec<aibp_core::GuardrailScore>,
    // The request's fail-open bypass tag, accumulated the same way and
    // for the same reason. First one sticks, matching the chain folds.
    bypass: &mut String,
    // The applied set. Both scans resolve the same context, so the first
    // non-empty chain's set is the request's.
    applied: &mut Vec<aibp_core::AppliedGuardrail>,
) -> Result<(), ProxyError> {
    let ctx = aibp_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &target.model_entry.id,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let chain = state.guardrail_index.resolve(&ctx);
    if chain.is_empty() {
        return Ok(());
    }
    if applied.is_empty() {
        *applied = chain.applied().to_vec();
    }
    let synth = aibp_gateway::ChatResponse {
        logprobs: None,
        more_choices: Vec::new(),
        id: String::new(),
        model: target.display_name().to_string(),
        message: aibp_gateway::ChatMessage::assistant(String::from_utf8_lossy(blob).into_owned()),
        finish_reason: aibp_gateway::FinishReason::Stop,
        usage: aibp_gateway::UsageStats::default(),
        service_tier: None,
    };
    let (verdict, hits) =
        aibp_guardrails::Guardrail::check_output_unmaskable_observed(&chain, &synth).await;
    monitor_hits.extend(hits);
    // See `scan_input_blob`.
    enforced_hits.extend(chain.enforced_hits());
    scores.extend(chain.scores());
    if bypass.is_empty() {
        if let Some(reason) = chain.bypass_reason() {
            *bypass = reason;
        }
    }
    if let aibp_guardrails::GuardrailVerdict::Block {
        reason,
        guardrail_name,
        unavailable,
    } = verdict
    {
        tracing::warn!(
            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
            guardrail_hook = "output",
            model = %target.display_name(),
            reason = %reason,
            "guardrail blocked jobs response",
        );
        return Err(crate::error::guardrail_block_error(
            "response",
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        ));
    }
    Ok(())
}

// ─────────────────────── response id rewrite ───────────────────────

/// Top-level id fields the gateway re-encodes on create/retrieve
/// responses so later calls route automatically. List responses are
/// forwarded untouched (LiteLLM parity — raw ids there fall back to
/// explicit/default routing on the next call).
const ID_FIELDS: &[&str] = &[
    "id",
    "input_file_id",
    "output_file_id",
    "error_file_id",
    "training_file",
    "validation_file",
];

fn rewrite_response_ids(v: &mut Value, model: &str) {
    let Some(obj) = v.as_object_mut() else { return };
    for field in ID_FIELDS {
        if let Some(Value::String(s)) = obj.get_mut(*field) {
            if !s.is_empty() && !s.starts_with(ROUTED_ID_PREFIX) {
                *s = encode_routed_id(s, model);
            }
        }
    }
    // Fine-tuning: `result_files` is an array of file ids.
    if let Some(Value::Array(files)) = obj.get_mut("result_files") {
        for f in files {
            if let Value::String(s) = f {
                if !s.is_empty() && !s.starts_with(ROUTED_ID_PREFIX) {
                    *s = encode_routed_id(s, model);
                }
            }
        }
    }
}

// ─────────────────────── telemetry plumbing ───────────────────────

/// Zero-token UsageEvent for one management call (create/list/retrieve/
/// cancel/delete). Same contract as the `/passthrough` event (#699),
/// but with the resolved Model attributed.
#[allow(clippy::too_many_arguments)]
fn emit_job_usage_event(
    state: &ProxyState,
    // The request's snapshot, loaded once by the handler (#941).
    snap: &aibp_core::AibpSnapshot,
    surface: crate::operation::Surface,
    request_id: &str,
    auth: &AuthenticatedKey,
    target: &JobTarget,
    status_code: u16,
    elapsed: Duration,
    client: &ClientContext,
    guardrail_monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    applied_guardrails: Vec<aibp_core::AppliedGuardrail>,
    // What an ENFORCING guardrail actually did to this request
    // (AIBP-Cloud#1330).
    guardrail_enforced_hits: Vec<aibp_core::GuardrailEnforcedHit>,
    guardrail_scores: Vec<aibp_core::GuardrailScore>,
    guardrail_bypassed_reason: String,
) {
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aibp_obs::UsageEvent::occurred_at_now(),
        model_id: target.model_entry.id.clone(),
        api_key_id: auth.entry.id.clone(),
        requested_model: target.display_name().to_string(),
        // The jobs surface only routes to a direct model, which is the entry
        // `requested_model` names here, including the auto-selected one.
        requested_model_id: target.model_entry.id.clone(),
        status_code,
        // Single-attempt endpoint: the attempt spans the whole request, so
        // the upstream figure and what the caller waited for coincide.
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        inbound_protocol: "openai".to_string(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.clone(),
        request_headers: client.request_headers.clone(),
        guardrail_monitor_hits,
        applied_guardrails,
        guardrail_enforced_hits,
        guardrail_scores,
        guardrail_bypassed_reason,
        ..Default::default()
    };
    let pk = crate::usage_attr::ResolvedPk::resolve(snap, &target.pk_entry.id);
    crate::usage_attr::apply_pk_telemetry(&mut event, &pk);
    crate::usage_attr::apply_caller_identity(&mut event, auth.jwt.as_ref(), &auth.caller());
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        surface,
        event,
        crate::usage_attr::usage_event_labels(&usage_model, &pk),
        None,
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ true,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    method: &Method,
    path: &str,
    target: Option<&JobTarget>,
    api_key_id: &str,
    status: u16,
    elapsed: Duration,
    request_id: &str,
    error: Option<&ProxyError>,
) {
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    let log_target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: method.as_str(),
        path,
        status,
        latency: elapsed,
        duration: elapsed,
        provider: target.map(|t| t.provider_label()).filter(|p| !p.is_empty()),
        model: target.map(|t| t.display_name()),
        upstream_model: log_target.upstream_model(),
        provider_key_id: log_target.provider_key_id(),
        api_key_id: Some(api_key_id),
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        request_id,
        // Files / batches / fine-tuning return resource ids the caller keeps
        // using, not a per-call response-object id — same reasoning as the
        // video-job id (AIBP-Cloud#1289).
        provider_request_id: None,
        served_by_model: None,
        routing_attempt_count: None,
        routing_fallback_count: None,
        error_kind,
        error: error.as_deref(),
        mcp: None,
        cache: None,
        request_body_bytes: None,
        response_body_bytes: None,
    });
}

/// Shared success/error tail for every handler: access log, metrics,
/// usage event, response header.
#[allow(clippy::too_many_arguments)]
fn finish(
    state: &ProxyState,
    snapshot: &aibp_core::AibpSnapshot,
    surface: crate::operation::Surface,
    method: Method,
    path: String,
    auth: &AuthenticatedKey,
    client: &ClientContext,
    started: Instant,
    request_id: String,
    result: Result<(Response, JobTarget), ProxyError>,
    monitor_hits: Vec<aibp_core::GuardrailMonitorHit>,
    enforced_hits: Vec<aibp_core::GuardrailEnforcedHit>,
    scores: Vec<aibp_core::GuardrailScore>,
    bypass: String,
    applied: Vec<aibp_core::AppliedGuardrail>,
) -> Response {
    let elapsed = started.elapsed();
    // `path` carries the real job/file id — bounded route template only.
    let endpoint = crate::normalize_endpoint_label(&path);
    match result {
        Ok((mut resp, target)) => {
            let status = resp.status().as_u16();
            emit_access_log(
                &method,
                &path,
                Some(&target),
                &auth.entry.id,
                status,
                elapsed,
                &request_id,
                None,
            );
            crate::request_metrics::record(
                state,
                endpoint,
                crate::request_metrics::Caller::new(auth),
                crate::request_metrics::Upstream {
                    provider: target.provider_label(),
                    model: target.display_name(),
                    ..Default::default()
                },
                status,
                elapsed,
            );
            emit_job_usage_event(
                state,
                snapshot,
                surface,
                &request_id,
                auth,
                &target,
                status,
                elapsed,
                client,
                monitor_hits,
                applied,
                enforced_hits,
                scores,
                bypass,
            );
            if let Ok(hv) = HeaderValue::from_str(&request_id) {
                resp.headers_mut().insert("x-aibp-request-id", hv);
            }
            resp
        }
        Err(err) => {
            let status = err.status().as_u16();
            emit_access_log(
                &method,
                &path,
