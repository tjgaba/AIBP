//! `/v1/videos` — unified video-generation surface (AIBP-Cloud#1118 Phase 1).
//!
//! Three typed routes following the submit → poll → fetch contract
//! established by the upstream videos API
//! (<https://platform.openai.com/docs/api-reference/videos>; field shape
//! pinned against the official `openai-python` SDK `types/video.py`):
//!
//! 1. `POST /v1/videos` — submit a generation task. Returns the video
//!    job object (`object: "video"`, `status: "queued"`).
//! 2. `GET /v1/videos/:id` — poll the job. Statuses normalise to the
//!    four-value enum `queued` / `in_progress` / `completed` / `failed`.
//! 3. `GET /v1/videos/:id/content` — deliver the finished video once the
//!    task has succeeded, per the provider's content mode: `Redirect` (302
//!    to the provider's signed, credential-free URL — Alibaba / Zhipu /
//!    Volcengine / Runway) or `Proxy` (the gateway streams the bytes from
//!    the provider's authenticated content endpoint with the provider
//!    credential injected — OpenAI Sora), constant-memory, never buffering
//!    the whole file.
//!
//! **Stateless task addressing**: the gateway persists nothing. The
//! caller-visible id is `base64url_nopad("<model_entry_id>:<upstream_task_id>")`
//! (for a Model Group, the id of the target that accepted the task)
//! — the GET routes decode it, re-resolve the Model row (and thus the
//! ProviderKey credential) from the live snapshot, and call the
//! provider's task endpoint. Same encode-routing-into-the-id approach as
//! the jobs surface (`jobs::encode_routed_id`), minus the `aibp-` prefix
//! since video ids never round-trip into other request bodies.
//!
//! **Phase 1 provider coverage** (dispatch by the Model's open
//! `provider` string, case-insensitive; any other provider returns 501
//! `not_implemented` on submit, folded to 404 on the GET routes):
//!
//! | provider | submit | poll | contract source |
//! |---|---|---|---|
//! | `alibaba` | `POST {root}/api/v1/services/aigc/video-generation/video-synthesis` (`X-DashScope-Async: enable` mandatory) | `GET {root}/api/v1/tasks/{task_id}` | <https://help.aliyun.com/zh/model-studio/text-to-video-api-reference> |
//! | `zhipuai` | `POST {root}/api/paas/v4/videos/generations` | `GET {root}/api/paas/v4/async-result/{id}` | <https://docs.bigmodel.cn/api-reference/%E6%A8%A1%E5%9E%8B-api/%E8%A7%86%E9%A2%91%E7%94%9F%E6%88%90%E5%BC%82%E6%AD%A5> |
//! | `volcengine` | `POST {root}/api/v3/contents/generations/tasks` | `GET {root}/api/v3/contents/generations/tasks/{id}` | official Ark SDK (`volcengine-python-sdk`, `volcenginesdkarkruntime/resources/content_generation/tasks.py` + `types/content_generation/content_generation_task.py`; the vendor doc pages render client-side only) |
//! | `runwayml` | `POST {root}/v1/text_to_video` (`X-Runway-Version` header mandatory on submit AND poll) | `GET {root}/v1/tasks/{id}` | official `runwayml` SDK (`sdk-python` `resources/text_to_video.py`, `resources/tasks.py`, `types/task_retrieve_response.py`) + <https://docs.dev.runwayml.com/api-details/versions/2024-11-06/> |
//! | `openai` | `POST {base}/v1/videos` (bearer; `base` defaults to `https://api.openai.com`) | `GET {base}/v1/videos/{id}` | official `openai-python` SDK (`resources/videos.py`, `types/video.py`, `types/video_create_params.py`) + <https://developers.openai.com/api/reference/resources/videos/> |
//!
//! Parameter mapping per provider (`seconds` / `size` from the unified
//! request; anything a provider does not support is omitted, never
//! guessed into a different parameter):
//!
//! | provider | `seconds` | `size` |
//! |---|---|---|
//! | `alibaba` | `parameters.duration` (int) | `parameters.size` `"W*H"` (early Wan families; wan2.7 tier fields are a tracked follow-up) |
//! | `zhipuai` | `duration` (int) | `size` `"WxH"` verbatim (the provider documents the same `WIDTHxHEIGHT` spelling) |
//! | `volcengine` | `duration` (int) | omitted — the provider expresses output dimensions as `resolution`/`ratio` quality tiers, which cannot represent an arbitrary `WIDTHxHEIGHT` without a lossy invented mapping |
//! | `runwayml` | `duration` (int) | `ratio` `"WIDTH:HEIGHT"` — the 2024-11-06 API expresses the output resolution as a `WIDTH:HEIGHT` string (a per-model enum of pixel resolutions, e.g. `"1280:720"`), so the unified `WIDTHxHEIGHT` maps losslessly by swapping the separator (mirrors the DashScope `x`→`*` treatment); the provider validates the value against its per-model enum |
//! | `openai` | `seconds` (string enum `"4"`/`"8"`/`"12"`) | `size` `"WIDTHxHEIGHT"` verbatim — the inbound surface is already OpenAI-shaped, so this is a near-identity mapping; the provider validates the concrete resolution enum |
//!
//! Status normalisation onto the unified four-value enum:
//!
//! | provider | queued | in_progress | completed | failed |
//! |---|---|---|---|---|
//! | `alibaba` | `PENDING` | `RUNNING` | `SUCCEEDED` | `FAILED` / `CANCELED` / `UNKNOWN` / other |
//! | `zhipuai` | — (no queued state) | `PROCESSING` | `SUCCESS` | `FAIL` / other |
//! | `volcengine` | `queued` | `running` | `succeeded` | `failed` / `cancelled` / `expired` / other |
//! | `runwayml` | `PENDING` / `THROTTLED` | `RUNNING` | `SUCCEEDED` | `FAILED` / `CANCELLED` / other |
//! | `openai` | `queued` | `in_progress` | `completed` | `failed` / other (1:1 — the SDK already types these four) |
//!
//! **Rate limiting**: submit enforces the model-level layers exactly like
//! chat / embeddings. The two GET routes deliberately pass `None` for the
//! model layer — normal client polling must not burn the model's RPM
//! (AIBP-Cloud#1118 decision 3). Key-level layers still apply.
//!
//! **Usage**: one zero-token UsageEvent per submit (mirrors the
//! passthrough / jobs convention). Per-second cost accounting is a
//! control-plane follow-up; the GET routes emit no usage events by
//! design (poll traffic would flood /logs with no billing signal).

use aibp_core::AppliedGuardrail;
use aibp_obs::{AccessLog, UsageEvent};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::{ErrorEnvelope, ProxyError};
use crate::reject::AibpPath;
use crate::state::ProxyState;

/// DashScope video-synthesis submit path (relative to the ProviderKey's
/// `api_base`). Source: Alibaba Model Studio text-to-video API reference.
const DASHSCOPE_SUBMIT_PATH: &str = "/api/v1/services/aigc/video-generation/video-synthesis";
/// DashScope async task poll path prefix.
const DASHSCOPE_TASK_PATH: &str = "/api/v1/tasks";
/// Zhipu BigModel async video-generation submit path. Source:
/// <https://docs.bigmodel.cn/api-reference/%E6%A8%A1%E5%9E%8B-api/%E8%A7%86%E9%A2%91%E7%94%9F%E6%88%90%E5%BC%82%E6%AD%A5>.
const ZHIPU_SUBMIT_PATH: &str = "/api/paas/v4/videos/generations";
/// Zhipu BigModel async result poll path prefix (same doc).
const ZHIPU_TASK_PATH: &str = "/api/paas/v4/async-result";
/// Ark content-generation tasks path — submit POSTs it, poll GETs
/// `{path}/{id}`. Source: official Ark SDK,
/// `volcenginesdkarkruntime/resources/content_generation/tasks.py`
/// (`self._post("/contents/generations/tasks", ...)` relative to the
/// `…/api/v3` client base).
const ARK_TASKS_PATH: &str = "/api/v3/contents/generations/tasks";
/// Runway text-to-video submit path. Runway's documented API base is the
/// bare host `https://api.dev.runwayml.com`; the `/v1` segment belongs to
/// the endpoint path, not the base. Source: official `runwayml` SDK,
/// `src/runwayml/resources/text_to_video.py`
/// (`self._post("/v1/text_to_video", ...)`).
const RUNWAY_SUBMIT_PATH: &str = "/v1/text_to_video";
/// Runway task poll path prefix — poll GETs `{path}/{id}`. Source:
/// official SDK `src/runwayml/resources/tasks.py` (`/v1/tasks/{id}`).
const RUNWAY_TASK_PATH: &str = "/v1/tasks";
/// The Runway API version header, required on EVERY request (submit and
/// poll) — a missing/unknown value 400s. Unlike DashScope's submit-only
/// async marker, this header must ride the poll GETs too. Source: official
/// SDK `src/runwayml/_client.py` (`X-Runway-Version`, default `2024-11-06`)
/// and <https://docs.dev.runwayml.com/api-details/versions/2024-11-06/>.
const RUNWAY_VERSION_HEADER: &str = "X-Runway-Version";
const RUNWAY_VERSION_VALUE: &str = "2024-11-06";
/// OpenAI Sora videos base path (version-independent — `build_openai_url`
/// joins it onto the api_base). Submit POSTs it, poll GETs `{path}/{id}`, content
/// GETs `{path}/{id}/content`. Source: official `openai-python` SDK,
/// `resources/videos.py` (`self._post("/videos", …)`,
/// `self._get("/videos/{video_id}", …)`,
/// `self._get("/videos/{video_id}/content", …)`).
const OPENAI_VIDEOS_PATH: &str = "/videos";

// ─────────────────────────── id codec ───────────────────────────

/// Encode `(model_entry_id, requested_alias, upstream_task_id)` into the
/// caller-visible video id:
/// `base64url_nopad("<model_entry_id>:<base64url_nopad(alias)>:<task_id>")`.
///
/// The alias segment carries the model name the caller REQUESTED at
/// submit time (which, for wildcard Models like `wan/*`, differs from
/// the stored display name). The GET routes re-run the key ACL against
/// this alias — the identical check the submit performed — so a key
/// allowlisted for `wan/turbo` can poll the task it submitted even
/// though it cannot access the literal `wan/*` display name. The alias
/// is itself base64url-encoded so it can never collide with the `:`
/// separators regardless of its content.
fn encode_video_id(model_entry_id: &str, alias: &str, task_id: &str) -> String {
    URL_SAFE_NO_PAD.encode(format!(
        "{model_entry_id}:{}:{task_id}",
        URL_SAFE_NO_PAD.encode(alias)
    ))
}

/// Decode a caller-supplied video id back to
/// `(model_entry_id, requested_alias, task_id)`. `None` for anything
/// that isn't a well-formed gateway id — the GET routes surface that as
/// 404 (the id can't name a task this gateway submitted). The first two
/// segments never contain `:` (UUID-shaped entry id, base64url alias),
/// so two `split_once` calls leave the remainder — which MAY contain
/// `:` — as the provider task id.
fn decode_video_id(id: &str) -> Option<(String, String, String)> {
    let bytes = URL_SAFE_NO_PAD.decode(id).ok()?;
    let s = String::from_utf8(bytes).ok()?;
    let (entry_id, rest) = s.split_once(':')?;
    let (alias_b64, task_id) = rest.split_once(':')?;
    let alias = String::from_utf8(URL_SAFE_NO_PAD.decode(alias_b64).ok()?).ok()?;
    if entry_id.is_empty() || alias.is_empty() || task_id.is_empty() {
        return None;
    }
    Some((entry_id.to_string(), alias, task_id.to_string()))
}

// ─────────────────────── status normalisation ───────────────────────

/// Map a DashScope `task_status` onto the four-value status enum of the
/// unified contract. `CANCELED` and `UNKNOWN` (task expired / not found
/// upstream) collapse to `failed` — from the caller's viewpoint the job
/// will never produce a video. Unrecognised strings also map to `failed`
/// rather than leaking provider taxonomy through the typed surface.
fn map_task_status(task_status: &str) -> &'static str {
    match task_status {
        "PENDING" => "queued",
        "RUNNING" => "in_progress",
        "SUCCEEDED" => "completed",
        _ => "failed",
    }
}

/// Map a Zhipu BigModel `task_status` onto the unified enum. The
/// provider documents exactly three states — `PROCESSING` / `SUCCESS` /
/// `FAIL` — with no distinct queued phase, so an accepted-but-unstarted
/// task surfaces as `in_progress`.
fn map_zhipu_status(task_status: &str) -> &'static str {
    match task_status {
        "PROCESSING" => "in_progress",
        "SUCCESS" => "completed",
        _ => "failed",
    }
}

/// Map an Ark content-generation task `status` onto the unified enum.
/// The SDK documents `queued` / `running` / `succeeded` / `failed` /
/// `cancelled` (the task-list filter also admits `expired`); everything
/// terminal-but-unsuccessful collapses to `failed`.
fn map_ark_status(status: &str) -> &'static str {
    match status {
        "queued" => "queued",
        "running" => "in_progress",
        "succeeded" => "completed",
        _ => "failed",
    }
}

/// Map a Runway task `status` onto the unified enum. The official SDK
/// discriminated union (`types/task_retrieve_response.py`) documents six
/// states: `PENDING` / `THROTTLED` (both pre-run — the task is accepted
/// but not yet executing → queued), `RUNNING` (in_progress), `SUCCEEDED`
/// (completed), and `FAILED` / `CANCELLED` (failed). Unrecognised strings
/// collapse to `failed` rather than leaking provider taxonomy.
fn map_runway_status(status: &str) -> &'static str {
    match status {
        "PENDING" | "THROTTLED" => "queued",
        "RUNNING" => "in_progress",
        "SUCCEEDED" => "completed",
        _ => "failed",
    }
}

/// Map an OpenAI Sora video job `status` onto the unified enum. The SDK
/// (`openai-python` `types/video.py`) already types `status` as exactly the
/// four unified values — `queued` / `in_progress` / `completed` / `failed` —
/// so this is an identity map that additionally collapses any unrecognised
/// string to `failed` rather than leaking a novel state through the surface.
fn map_openai_status(status: &str) -> &'static str {
    match status {
        "queued" => "queued",
        "in_progress" => "in_progress",
        "completed" => "completed",
        _ => "failed",
    }
}

// ─────────────────────────── wire shapes ───────────────────────────

/// The request body accepted by `POST /v1/videos`. Field names and
/// semantics follow the upstream videos API (`VideoCreateParams` in the
/// official SDK): `prompt` required, `seconds` a duration in seconds,
/// `size` a `WIDTHxHEIGHT` resolution. `model` is required here (the
/// gateway has no default video model). Unknown fields (e.g.
/// `input_reference`) are ignored in Phase 1.
#[derive(Debug, Deserialize)]
pub struct VideoCreateBody {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub seconds: Option<SecondsField>,
    #[serde(default)]
    pub size: Option<String>,
}

/// The upstream contract types `seconds` as a string enum (`"4"`, `"8"`,
/// `"12"`); accept a bare integer too so curl-first callers aren't
/// punished for the obvious spelling.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum SecondsField {
    Int(u64),
    Str(String),
}

impl SecondsField {
    /// Normalise to a positive integer number of seconds.
    fn as_secs(&self) -> Result<u64, ProxyError> {
        let n = match self {
            SecondsField::Int(n) => *n,
            SecondsField::Str(s) => s.trim().parse::<u64>().map_err(|_| {
                ProxyError::InvalidRequest(format!(
                    "`seconds` must be a positive integer, got {s:?}"
                ))
            })?,
        };
        if n == 0 {
            return Err(ProxyError::InvalidRequest(
                "`seconds` must be a positive integer".into(),
            ));
        }
        Ok(n)
    }
}

/// The video job object returned by all three routes — field names per
/// the upstream videos API (`Video` in the official SDK): `id`,
/// `object: "video"`, `model`, `status`, `progress`, `created_at`, plus
/// `seconds` / `size` / `error` when known. Optional fields are omitted
/// (not `null`) when the stateless gateway cannot recover them from the
/// provider's task response.
#[derive(Debug, Serialize)]
struct VideoObject {
    id: String,
    object: &'static str,
    model: String,
    status: &'static str,
    progress: u32,
    /// Unix seconds. Populated at submit time; the DashScope poll
    /// response reports no machine-readable creation timestamp and the
    /// gateway stores nothing, so poll responses carry 0.
    created_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    seconds: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<VideoErrorObject>,
}

/// `error` payload on a failed job: `{code, message}` per the upstream
/// contract (`VideoCreateError` in the official SDK).
#[derive(Debug, Serialize)]
struct VideoErrorObject {
    code: String,
    message: String,
}

// ─────────────────── normalised provider task views ───────────────────

/// A provider submit response reduced to what the unified surface needs.
struct SubmitView {
    task_id: String,
    /// Already-normalised unified status.
    status: &'static str,
}

/// A provider poll response reduced to what the unified surface needs.
struct PollView {
    /// Already-normalised unified status.
    status: &'static str,
    /// The downloadable video URL (set when the task succeeded and the
    /// provider reports one).
    video_url: Option<String>,
    /// Generated duration in seconds, when the provider reports it.
    seconds: Option<String>,
    /// Real completion percentage (0–100), when the provider reports a
    /// granular value (Sora). `None` for providers that expose no progress —
    /// those fall back to the binary 0/100 derived from `status`.
    progress: Option<u32>,
    /// Failure detail, populated only when `status == "failed"`.
    error_code: Option<String>,
    error_message: Option<String>,
}

fn upstream_decode(msg: &str) -> ProxyError {
    ProxyError::Bridge(aibp_gateway::BridgeError::UpstreamDecode(msg.to_string()))
}

// ─────────────────────── DashScope param mapping ───────────────────────

/// Build the DashScope submit body from the unified request.
///
/// - `seconds` → `parameters.duration` (integer seconds).
/// - `size` `"WIDTHxHEIGHT"` → `parameters.size` `"WIDTH*HEIGHT"` — the
///   explicit-dimension parameter the Wan model families document. (The
///   wan2.7 line replaced `size` with `resolution`/`ratio` quality
///   tiers, which cannot represent an arbitrary WIDTHxHEIGHT without a
///   lossy invented mapping — callers targeting those models should omit
///   `size`; a tier mapping is a documented follow-up.)
/// - Unset params are omitted entirely; `parameters` itself is omitted
///   when empty.
fn dashscope_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut parameters = serde_json::Map::new();
    if let Some(secs) = seconds {
        parameters.insert("duration".into(), serde_json::json!(secs));
    }
    if let Some(size) = size {
        parameters.insert("size".into(), serde_json::json!(map_size(size)?));
    }
    let mut body = serde_json::json!({
        "model": upstream_model,
        "input": { "prompt": prompt },
    });
    if !parameters.is_empty() {
        body["parameters"] = serde_json::Value::Object(parameters);
    }
    Ok(body)
}

/// `"1280x720"` → `"1280*720"`. Strict `WIDTHxHEIGHT` digits-only shape;
/// anything else is a 400 before the provider is contacted.
fn map_size(size: &str) -> Result<String, ProxyError> {
    let valid = size
        .split_once('x')
        .is_some_and(|(w, h)| is_dim(w) && is_dim(h));
    if !valid {
        return Err(ProxyError::InvalidRequest(format!(
            "`size` must be formatted as WIDTHxHEIGHT (e.g. \"1280x720\"), got {size:?}"
        )));
    }
    Ok(size.replacen('x', "*", 1))
}

fn is_dim(s: &str) -> bool {
    !s.is_empty() && s.len() <= 5 && s.bytes().all(|b| b.is_ascii_digit())
}

/// Validate the unified `WIDTHxHEIGHT` shape without rewriting it —
/// Zhipu documents the identical spelling (`"1920x1080"`, `"1280x720"`,
/// …), so the value passes through verbatim once validated.
fn require_wxh(size: &str) -> Result<&str, ProxyError> {
    let valid = size
        .split_once('x')
        .is_some_and(|(w, h)| is_dim(w) && is_dim(h));
    if !valid {
        return Err(ProxyError::InvalidRequest(format!(
            "`size` must be formatted as WIDTHxHEIGHT (e.g. \"1280x720\"), got {size:?}"
        )));
    }
    Ok(size)
}

/// Build the Zhipu BigModel submit body: flat `{model, prompt}` plus
/// optional `duration` (int seconds) and `size` (`WIDTHxHEIGHT`,
/// verbatim — the provider documents the same spelling as the unified
/// contract). Unset params are omitted.
fn zhipu_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut body = serde_json::json!({
        "model": upstream_model,
        "prompt": prompt,
    });
    if let Some(secs) = seconds {
        body["duration"] = serde_json::json!(secs);
    }
    if let Some(size) = size {
        body["size"] = serde_json::json!(require_wxh(size)?);
    }
    Ok(body)
}

/// Build the Ark content-generation submit body: `{model, content:
/// [{type: "text", text: prompt}]}` plus optional top-level `duration`
/// (int seconds) — the exact field set of the official SDK's
/// `tasks.create(model=…, content=…, duration=…, resolution=…, …)`.
///
/// `size` is deliberately NOT forwarded: the provider expresses output
/// dimensions as `resolution` ("720p"/"1080p") + `ratio` ("16:9") tiers,
/// which cannot represent an arbitrary `WIDTHxHEIGHT` without a lossy
/// invented mapping (the same reasoning that keeps wan2.7 tier mapping a
/// follow-up). The provider default applies; a debug line records the
/// drop for operators.
fn ark_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    if let Some(size) = size {
        // Still validate the shape so a malformed value fails fast and
        // identically across providers.
        require_wxh(size)?;
        tracing::debug!(
            size = %size,
            "`size` is not forwarded to this provider (tier-based resolution/ratio \
             fields only); provider default applies"
        );
    }
    let mut body = serde_json::json!({
        "model": upstream_model,
        "content": [{ "type": "text", "text": prompt }],
    });
    if let Some(secs) = seconds {
        body["duration"] = serde_json::json!(secs);
    }
    Ok(body)
}

/// `"1280x720"` → `"1280:720"`. Runway's 2024-11-06 API expresses the
/// output resolution as `ratio` in `WIDTH:HEIGHT` form (a per-model enum
/// of pixel resolutions — e.g. `"1280:720"`, `"1920:1080"` — no longer an
/// aspect like `16:9`), so the unified `WIDTHxHEIGHT` maps losslessly by a
/// separator swap, mirroring the DashScope `x`→`*` treatment. The strict
/// digit shape is validated first (shared `require_wxh`) so a malformed
/// value 400s before the provider is contacted; the provider itself
/// validates the result against its per-model resolution enum.
fn map_runway_ratio(size: &str) -> Result<String, ProxyError> {
    Ok(require_wxh(size)?.replacen('x', ":", 1))
}

/// Build the Runway text-to-video submit body: `{model, promptText}` plus
/// optional `ratio` (from `size`, `WIDTH:HEIGHT`) and `duration` (int
/// seconds). Field names are the wire aliases the official SDK pins
/// (`src/runwayml/types/text_to_video_create_params.py`: `promptText`,
/// `ratio`, `duration`). Unset params are omitted; Runway requires `ratio`
/// for several models, so omitting `size` lets the provider return its own
/// "ratio required" 400 rather than the gateway inventing a default.
fn runway_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut body = serde_json::json!({
        "model": upstream_model,
        "promptText": prompt,
    });
    if let Some(secs) = seconds {
        body["duration"] = serde_json::json!(secs);
    }
    if let Some(size) = size {
        body["ratio"] = serde_json::json!(map_runway_ratio(size)?);
    }
    Ok(body)
}

/// Build the OpenAI Sora submit body: `{model, prompt}` plus optional
/// `seconds` (rendered as the string enum `"4"`/`"8"`/`"12"` the create
/// param types) and `size` (`WIDTHxHEIGHT`, verbatim). The inbound surface
/// is already OpenAI-shaped, so this is a near-identity mapping — the only
/// transform is rendering the normalised integer `seconds` back to a string.
/// Field names/values pinned against the official `openai-python` SDK
/// (`types/video_create_params.py`: `model` = `sora-2` / `sora-2-pro`,
/// `prompt`, `seconds` = `Literal["4","8","12"]`, `size` = the
/// `WIDTHxHEIGHT` resolution enum). Unset params are omitted; `size` shape
/// is validated by the shared `require_wxh` so a malformed value 400s before
/// the provider is contacted, while the provider validates the concrete
/// resolution enum.
fn openai_submit_body(
    upstream_model: &str,
    prompt: &str,
    seconds: Option<u64>,
    size: Option<&str>,
) -> Result<serde_json::Value, ProxyError> {
    let mut body = serde_json::json!({
        "model": upstream_model,
        "prompt": prompt,
    });
    if let Some(secs) = seconds {
        body["seconds"] = serde_json::json!(secs.to_string());
    }
    if let Some(size) = size {
        body["size"] = serde_json::json!(require_wxh(size)?);
    }
    Ok(body)
}

// ─────────────────────── provider dispatch ───────────────────────

/// The provider families the videos surface can drive. Dispatch is a
/// plain match on the Model's open `provider` string — three adapters do
/// not justify a trait registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoProvider {
    /// Alibaba Model Studio / DashScope (Wan). Provider string `alibaba`.
    Alibaba,
    /// Zhipu BigModel (CogVideoX family). Provider string `zhipuai` —
    /// the canonical vendor id the control-plane catalog uses.
    Zhipu,
    /// Volcengine Ark (Seedance family). Provider string `volcengine` —
    /// the vendor's own name (the public model catalog carries no
    /// canonical id for this vendor; the CP catalog entry is tracked
    /// follow-up work).
    Volcengine,
    /// Runway (Gen family plus Runway-hosted Veo, e.g. veo3/veo3.1, via the Runway Developer API — distinct from Google-direct Veo). Provider
    /// string `runwayml` — the models.dev canonical vendor id; the short
    /// `runway` spelling is accepted too (the zhipuai/zhipu precedent).
    /// First overseas provider on this surface: its task `output` is an
    /// array of signed, self-authenticating URLs, a clean fit for the 302
    /// content route.
    Runway,
    /// OpenAI Sora (`sora-2` / `sora-2-pro`). Provider string `openai`.
    /// First `Proxy`-delivery consumer: the finished video is fetched from
    /// `GET {base}/videos/{id}/content` with the provider credential (the
    /// job object carries no downloadable URL), so the gateway streams the
    /// bytes back rather than 302-redirecting. Also the first video provider
    /// WITH a built-in default base (`https://api.openai.com`, the same the
    /// chat path uses) — an openai video Model with no `api_base` falls back
    /// to it, unlike the other four (`api_base` required).
    Openai,
}

impl VideoProvider {
    fn from_provider(provider: &str) -> Option<Self> {
        if provider.eq_ignore_ascii_case("alibaba") {
            Some(Self::Alibaba)
        } else if provider.eq_ignore_ascii_case("zhipuai")
            // `zhipuai` is the catalog-canonical id; accept the common
            // short spelling too so an operator-typed `zhipu` Model
            // doesn't 501 on the one surface that dispatches by vendor.
            || provider.eq_ignore_ascii_case("zhipu")
        {
            Some(Self::Zhipu)
        } else if provider.eq_ignore_ascii_case("volcengine") {
            Some(Self::Volcengine)
        } else if provider.eq_ignore_ascii_case("runwayml")
            // `runwayml` is the models.dev-canonical id; accept the common
            // short spelling too (same tolerance as zhipuai/zhipu).
            || provider.eq_ignore_ascii_case("runway")
        {
            Some(Self::Runway)
        } else if provider.eq_ignore_ascii_case("openai") {
            Some(Self::Openai)
        } else {
            None
        }
    }

    /// The vendor host root for the native task endpoints, derived from
    /// the ProviderKey `api_base`. Each vendor's OpenAI-compatible base
    /// (what every chat example pre-fills) carries a version suffix that
    /// must not be doubled into the task paths; strip ONE known suffix.
    fn root(self, base: &str) -> &str {
        let trimmed = base.trim_end_matches('/');
        let suffixes: &[&str] = match self {
            Self::Alibaba => &["/compatible-mode/v1", "/api/v1", "/v1"],
            // The CP catalog pre-fills `https://open.bigmodel.cn/api/paas/v4`.
            Self::Zhipu => &["/api/paas/v4"],
            // The common Ark base is `https://ark.cn-beijing.volces.com/api/v3`.
            Self::Volcengine => &["/api/v3"],
            // Runway's documented api_base is the bare host
            // `https://api.dev.runwayml.com` — the `/v1` lives in the
            // endpoint paths, not the base — so there is no version suffix
            // to strip (no stripper invented per the PR brief).
            Self::Runway => &[],
            // OpenAI composes its URLs via `build_openai_url`, which
            // preserves whatever root the api_base carries, so `root`
            // is never consulted for it.
            Self::Openai => &[],
        };
        for suffix in suffixes {
            if let Some(rest) = trimmed.strip_suffix(suffix) {
                return rest.trim_end_matches('/');
            }
        }
        trimmed
    }

    fn submit_url(self, base: &str) -> String {
        // OpenAI uses the version-independent `/videos` path under the
        // shared `build_openai_url` joiner; the other four compose the
        // vendor's versioned path onto the stripped host root.
        if self == Self::Openai {
            return crate::dispatch::build_openai_url(base, OPENAI_VIDEOS_PATH);
        }
        let root = self.root(base);
        match self {
            Self::Alibaba => format!("{root}{DASHSCOPE_SUBMIT_PATH}"),
            Self::Zhipu => format!("{root}{ZHIPU_SUBMIT_PATH}"),
            Self::Volcengine => format!("{root}{ARK_TASKS_PATH}"),
            Self::Runway => format!("{root}{RUNWAY_SUBMIT_PATH}"),
            Self::Openai => unreachable!("handled above"),
        }
    }

    fn poll_url(self, base: &str, task_id: &str) -> String {
        if self == Self::Openai {
            return crate::dispatch::build_openai_url(
                base,
                &format!("{OPENAI_VIDEOS_PATH}/{task_id}"),
            );
        }
        let root = self.root(base);
        match self {
            Self::Alibaba => format!("{root}{DASHSCOPE_TASK_PATH}/{task_id}"),
            Self::Zhipu => format!("{root}{ZHIPU_TASK_PATH}/{task_id}"),
            Self::Volcengine => format!("{root}{ARK_TASKS_PATH}/{task_id}"),
            Self::Runway => format!("{root}{RUNWAY_TASK_PATH}/{task_id}"),
            Self::Openai => unreachable!("handled above"),
        }
    }

    fn submit_body(
        self,
        upstream_model: &str,
        prompt: &str,
        seconds: Option<u64>,
        size: Option<&str>,
    ) -> Result<serde_json::Value, ProxyError> {
        match self {
            Self::Alibaba => dashscope_submit_body(upstream_model, prompt, seconds, size),
            Self::Zhipu => zhipu_submit_body(upstream_model, prompt, seconds, size),
            Self::Volcengine => ark_submit_body(upstream_model, prompt, seconds, size),
            Self::Runway => runway_submit_body(upstream_model, prompt, seconds, size),
            Self::Openai => openai_submit_body(upstream_model, prompt, seconds, size),
        }
    }

    /// DashScope alone requires the async-mode marker on submit
    /// (omitting it rejects video-synthesis calls outright).
    fn submit_headers_async(self) -> bool {
        self == Self::Alibaba
    }

    /// A provider header that must ride EVERY request — submit and poll
    /// alike — returned as `(name, value)`. Runway's API version header is
    /// mandatory on all calls (a missing value 400s), unlike DashScope's
    /// submit-only async marker. Returns `None` for providers that need no
    /// such header.
    fn all_request_header(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Runway => Some((RUNWAY_VERSION_HEADER, RUNWAY_VERSION_VALUE)),
            _ => None,
        }
    }

    /// Reduce a provider submit response to the task id + initial
    /// unified status.
    fn parse_submit(self, v: &serde_json::Value) -> Result<SubmitView, ProxyError> {
        match self {
            Self::Alibaba => {
                let output = v
                    .get("output")
                    .ok_or_else(|| upstream_decode("submit response has no `output` object"))?;
                let task_id = nonempty_str(output.get("task_id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                let status = map_task_status(
                    output
                        .get("task_status")
                        .and_then(|s| s.as_str())
                        .unwrap_or("PENDING"),
                );
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status,
                })
            }
            Self::Zhipu => {
                // `{model, id, request_id, task_status}` per the vendor doc.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                let status = map_zhipu_status(
                    v.get("task_status")
                        .and_then(|s| s.as_str())
                        .unwrap_or("PROCESSING"),
                );
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status,
                })
            }
            Self::Volcengine => {
                // `ContentGenerationTaskID { id }` per the official SDK —
                // the create response carries no status; a just-created
                // task is queued.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status: "queued",
                })
            }
            Self::Runway => {
                // `NewTaskCreatedResponse { id }` per the official SDK
                // (`types/text_to_video_create_response.py`) — the create
                // response carries no status; a just-created task is queued.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status: "queued",
                })
            }
            Self::Openai => {
                // The OpenAI video job object `{id, status, progress, …}`
                // (`openai-python` `types/video.py`) — a real `status` rides
                // the create response (unlike Ark/Runway), so map it through
                // rather than assuming `queued`.
                let task_id = nonempty_str(v.get("id"))
                    .ok_or_else(|| upstream_decode("submit response has no task id"))?;
                let status =
                    map_openai_status(v.get("status").and_then(|s| s.as_str()).unwrap_or("queued"));
                Ok(SubmitView {
                    task_id: task_id.to_string(),
                    status,
                })
            }
        }
    }

    /// Reduce a provider poll response to the unified task view.
    fn parse_poll(self, v: &serde_json::Value) -> Result<PollView, ProxyError> {
        match self {
            Self::Alibaba => {
                let output = v
                    .get("output")
                    .ok_or_else(|| upstream_decode("task response has no `output` object"))?;
                let status = map_task_status(
                    output
                        .get("task_status")
                        .and_then(|s| s.as_str())
                        .unwrap_or("UNKNOWN"),
                );
                // Per-field `as_u64` so a present-but-null
                // `output_video_duration` still falls back to `duration`
                // (a bare `.get(..).or_else(..)` would see `Some(Null)`
                // and never try the fallback key).
                let seconds = v
                    .get("usage")
                    .and_then(|u| {
                        u.get("output_video_duration")
                            .and_then(|d| d.as_u64())
                            .or_else(|| u.get("duration").and_then(|d| d.as_u64()))
                    })
                    .map(|d| d.to_string());
                Ok(PollView {
                    status,
                    video_url: nonempty_str(output.get("video_url")).map(str::to_string),
                    seconds,
                    progress: None,
                    error_code: nonempty_str(output.get("code")).map(str::to_string),
                    error_message: nonempty_str(output.get("message")).map(str::to_string),
                })
            }
            Self::Zhipu => {
                // `{task_status, video_result: [{url, cover_image_url}]}`
                // per the vendor doc; no per-task failure detail is
                // documented, so a failed task carries the generic error.
                let status = map_zhipu_status(
                    v.get("task_status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `task_status`"))?,
                );
                let video_url = v
                    .get("video_result")
                    .and_then(|r| r.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|first| nonempty_str(first.get("url")))
                    .map(str::to_string);
                Ok(PollView {
                    status,
                    video_url,
                    seconds: None,
                    progress: None,
                    error_code: None,
                    error_message: None,
                })
            }
            Self::Volcengine => {
                // `ContentGenerationTask { status, content.video_url,
                // error {code, message}, duration, … }` per the official SDK.
                let status = map_ark_status(
                    v.get("status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `status`"))?,
                );
                let seconds = v
                    .get("duration")
                    .and_then(|d| d.as_u64())
                    .map(|d| d.to_string());
                Ok(PollView {
                    status,
                    video_url: v
                        .get("content")
                        .and_then(|c| nonempty_str(c.get("video_url")))
                        .map(str::to_string),
                    seconds,
                    progress: None,
                    error_code: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("code")))
                        .map(str::to_string),
                    error_message: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("message")))
                        .map(str::to_string),
                })
            }
            Self::Runway => {
                // `TaskRetrieveResponse { status, output: [url, …],
                // failure, failureCode }` per the official SDK
                // (`types/task_retrieve_response.py`). `output` is a bare
                // array of signed URLs, present only on SUCCEEDED — take
                // the first for the 302. Failure detail is the human
                // `failure` string + machine `failureCode` (camelCase wire
                // alias). No per-task duration is reported on the wire.
                let status = map_runway_status(
                    v.get("status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `status`"))?,
                );
                let video_url = v
                    .get("output")
                    .and_then(|o| o.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|first| first.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                Ok(PollView {
                    status,
                    video_url,
                    seconds: None,
                    progress: None,
                    error_code: nonempty_str(v.get("failureCode")).map(str::to_string),
                    error_message: nonempty_str(v.get("failure")).map(str::to_string),
                })
            }
            Self::Openai => {
                // `Video { status, progress, seconds, error {code, message} }`
                // per the SDK (`openai-python` `types/video.py`). The job
                // object carries NO downloadable URL — the finished bytes come
                // from the separate `…/content` endpoint (Proxy delivery), so
                // `video_url` stays None. `progress` is a real 0–100 percentage
                // and is passed through (the other providers report only a
                // binary 0/100 derived from status). `seconds` is a string on
                // the wire.
                let status = map_openai_status(
                    v.get("status")
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| upstream_decode("task response has no `status`"))?,
                );
                let progress = v
                    .get("progress")
                    .and_then(|p| p.as_u64())
                    .map(|p| p.min(100) as u32);
                Ok(PollView {
                    status,
                    video_url: None,
                    seconds: nonempty_str(v.get("seconds")).map(str::to_string),
                    progress,
                    error_code: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("code")))
                        .map(str::to_string),
                    error_message: v
                        .get("error")
                        .and_then(|e| nonempty_str(e.get("message")))
                        .map(str::to_string),
                })
            }
        }
    }

    /// Decide how the content route delivers a **completed** task's video.
    ///
    /// - Signed-URL providers (Alibaba / Zhipu / Volcengine / Runway) return
    ///   [`ContentDelivery::Redirect`] carrying the poll-surfaced public URL —
    ///   the existing zero-bandwidth 302 path.
    /// - Proxy-delivery providers (OpenAI Sora; later Google-direct / Vertex
    ///   Veo, Azure Sora) return [`ContentDelivery::Proxy`] carrying the
    ///   provider's authenticated content endpoint. The job object exposes no
    ///   downloadable URL, so the gateway must fetch the bytes itself with the
    ///   provider credential and stream them back.
    ///
    /// The task id is charset-guarded before it is interpolated into the new
    /// content-proxy URL (the same guard `poll_task` applies before the poll
    /// URL) so an attacker-suppliable decoded id can never smuggle path
    /// segments into the upstream request.
    fn content_delivery(
        self,
        base: &str,
        task_id: &str,
        poll: &PollView,
    ) -> Result<ContentDelivery, ProxyError> {
        match self {
            Self::Openai => {
                crate::jobs::require_safe_upstream_id(task_id)?;
                Ok(ContentDelivery::Proxy {
                    url: crate::dispatch::build_openai_url(
                        base,
                        &format!("{OPENAI_VIDEOS_PATH}/{task_id}/content"),
                    ),
                })
            }
            _ => {
                let video_url = poll.video_url.as_deref().ok_or_else(|| {
                    ProxyError::Bridge(aibp_gateway::BridgeError::UpstreamDecode(
                        "completed task has no video URL".into(),
                    ))
                })?;
                Ok(ContentDelivery::Redirect(video_url.to_string()))
            }
        }
    }
}

/// How the content route delivers a completed task's finished video.
enum ContentDelivery {
    /// 302 to a signed, credential-free provider URL (existing path).
    Redirect(String),
    /// Gateway-mediated download: GET the provider's authenticated content
    /// endpoint with the provider credential and stream the bytes back to the
    /// caller with constant memory. The credential never reaches the client.
    Proxy { url: String },
}

/// A non-empty string field, if present.
fn nonempty_str(v: Option<&serde_json::Value>) -> Option<&str> {
    v.and_then(|v| v.as_str()).filter(|s| !s.is_empty())
}

/// Best-effort extraction of a vendor error envelope's message from a
/// non-2xx upstream body. DashScope puts `{code, message}` at the top level;
/// the OpenAI-style vendors nest `{error: {code, message}}`. Falls back to a
/// generic marker for non-JSON or fieldless bodies so a typed error is always
/// producible. Shared by the JSON task calls ([`provider_call`]) and the
/// content-proxy path ([`proxy_content`]) — both must map a non-2xx upstream
/// to a typed error rather than surfacing the raw body.
fn parse_provider_error_message(bytes: &[u8]) -> String {
    let parsed: Option<serde_json::Value> = serde_json::from_slice(bytes).ok();
    parsed
        .and_then(|p| {
            let scope = if p.get("error").is_some() {
                p.get("error").cloned().unwrap_or_default()
            } else {
                p
            };
            let code = nonempty_str(scope.get("code")).map(str::to_string);
            let msg = nonempty_str(scope.get("message")).map(str::to_string);
            match (code, msg) {
                (Some(code), Some(msg)) => Some(format!("{code}: {msg}")),
                (None, Some(msg)) => Some(msg),
                (Some(code), None) => Some(code),
                (None, None) => None,
            }
        })
        .unwrap_or_else(|| "upstream error".to_string())
}

// ─────────────────────── resolved dispatch target ───────────────────────

/// Everything the three handlers need after resolving a Model for the
/// videos surface: entry identity for telemetry, PK credential, base URL.
struct VideoTarget {
    model_entry: std::sync::Arc<aibp_core::ResourceEntry<aibp_core::Model>>,
    pk_id: String,
    provider: VideoProvider,
    provider_label: String,
    base_url: String,
    secret: String,
    /// The ProviderKey's connection overrides, resolved with the target so
    /// every round-trip on this surface (submit, poll, content fetch)
    /// dials the endpoint the same way.
    conn: Option<aibp_core::models::provider_key::UpstreamConnection>,
    /// The ProviderKey's rendered `default_headers`, resolved once when the
    /// target is resolved so every round-trip on this surface (submit,
    /// poll, content fetch) sends the same set (AIBP-Cloud#1112).
    extra_headers: Vec<(axum::http::HeaderName, axum::http::HeaderValue)>,
    /// The client headers this ProviderKey's `forward_client_headers`
    /// admits, resolved from the same inbound request and reused on the
    /// same round-trips (AIBP-Cloud#1167). Kept beside `extra_headers`
    /// because it OVERWRITES its slots while `extra_headers` merges with
    /// skip-if-present — a forwarded credential is meant to displace the
    /// gateway's own.
    forwarded_client: aibp_gateway::ForwardedClientHeaders,
}

impl VideoTarget {
    fn display_name(&self) -> &str {
        &self.model_entry.value.display_name
    }
}

/// Shared resolve → ACL → IP-allowlist → provider gate for a Model on the
/// videos surface. `acl_name` is the name the caller's key is checked
/// against (the requested alias on submit, the stored display name on the
/// GET routes).
fn resolve_video_target(
    snapshot: &aibp_core::AibpSnapshot,
    auth: &AuthenticatedKey,
    model_entry: std::sync::Arc<aibp_core::ResourceEntry<aibp_core::Model>>,
    acl_name: &str,
    client_ctx: &ClientContext,
) -> Result<Result<VideoTarget, Response>, ProxyError> {
    if !auth.key().can_access(snapshot, acl_name) {
        return Err(ProxyError::ModelForbidden(acl_name.to_string()));
    }
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    let provider = crate::dispatch::require_provider(&model_entry.value)?.to_string();
    // Providers outside the mapped set get a typed 501 so callers can
    // tell "wrong provider" from "wrong request" (folded to 404 on the
    // GET routes by resolve_get_target). MiniMax (Files-API fetch
    // indirection) is the tracked Phase 2 follow-up.
    let Some(video_provider) = VideoProvider::from_provider(&provider) else {
        let env = ErrorEnvelope::new(
            format!("provider {provider:?} is not yet supported on /v1/videos"),
            "not_implemented",
        );
        return Ok(Err((StatusCode::NOT_IMPLEMENTED, Json(env)).into_response()));
    };

    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, &model_entry.value)?;
    // Of the mapped vendors only OpenAI has a built-in default api_base (the
    // same one the chat path uses) — an openai video Model with no `api_base`
    // falls back to it. The other four express regional endpoints, so their
    // ProviderKey must carry `api_base`; a missing one surfaces the standard
    // error.
    let base_url = match crate::dispatch::resolve_base_url(&pk_entry.value) {
        Ok(b) => b,
        Err(_) if video_provider == VideoProvider::Openai => {
            aibp_provider_openai::OPENAI_DEFAULT_BASE.to_string()
        }
        Err(e) => return Err(e),
    };
    let secret = crate::dispatch::require_api_key(&pk_entry.value, &model_entry.value)?.to_string();

    let header_ctx = crate::dispatch::upstream_header_ctx(
        &pk_entry.value,
        &pk_entry.id,
        &model_entry.value,
        &model_entry.id,
        client_ctx,
    );
    let forwarded_client = aibp_gateway::ForwardedClientHeaders::resolve(&header_ctx);
    let extra_headers = aibp_gateway::resolve_default_headers(&header_ctx);
    Ok(Ok(VideoTarget {
        pk_id: pk_entry.id.to_string(),
        conn: pk_entry.value.upstream_connection(),
        provider: video_provider,
        provider_label: provider.to_ascii_lowercase(),
        base_url,
        secret,
        model_entry,
        extra_headers,
        forwarded_client,
    }))
}

// ─────────────────────── upstream plumbing ───────────────────────

/// [`provider_call_once`] under the target model's retry budget.
async fn provider_call(
    state: &ProxyState,
    target: &VideoTarget,
    method: reqwest::Method,
    url: &str,
    body: Option<&serde_json::Value>,
    request_id: &str,
) -> Result<serde_json::Value, ProxyError> {
    // Every /v1/videos JSON round-trip after the submit — poll, content-URL
    // fetch — funnels through here, so wrapping this one function gives
    // those routes a retry budget. The submit walks a Model Group's targets
    // instead (`dispatch_create`), with the same permit.
    let timeout =
        crate::routing::effective_timeouts(&target.model_entry.value, None, state.default_timeouts)
            .request;
    crate::routing::retrying_dispatch_gated(
        state,
        &target.model_entry.value,
        "/v1/videos",
        |e| retry_permit(&method, e),
        || {
            let call = provider_call_once(
                state,
                target,
                method.clone(),
                url,
                body,
                request_id,
                timeout,
            );
            async move {
                let result = call.await;
                note_deployment(state, target, result.as_ref().map(|_| 200));
                result
            }
        },
    )
    .await
    .map_err(ProxyError::Bridge)
}

/// One follow-up round-trip's `aibp_deployment_*` sample; the submit is
/// counted by its routing loop instead.
fn note_deployment(
    state: &ProxyState,
    target: &VideoTarget,
    outcome: Result<u16, &aibp_gateway::BridgeError>,
) {
    let status = match outcome {
        Ok(status) => status,
        Err(e) if e.reached_upstream() => e.http_status(),
        Err(_) => return,
    };
    crate::attempt::RoutingTelemetry::record_deployment(state, &target.model_entry.id, status);
}

/// Whether a failed round-trip may be replayed (same target or, on the
/// submit, the next target of a Model Group).
///
/// The submit POST creates a PAID generation task, so a failure after the
/// upstream returned its status (a body-read or parse failure —
/// `UpstreamDecode`) must not be replayed: the task exists upstream, its id
/// was in the lost body, and a retry would start a second one the caller
/// also can't see. Send-phase transport failures stay retryable for POST
/// too — whether the request arrived is unknowable, and the provider SDKs
/// make the same call for their own paid generation POSTs. GETs (poll /
/// content URL) retry everything.
fn retry_permit(method: &reqwest::Method, e: &aibp_gateway::BridgeError) -> bool {
    method == reqwest::Method::GET || !matches!(e, aibp_gateway::BridgeError::UpstreamDecode(_))
}

/// One provider HTTP round-trip: Bearer auth (all three vendors),
/// provider-specific submit headers, the given E2E timeout, cooldown
/// accounting on transport failures (parity with jobs / passthrough,
/// #701). Non-2xx responses map to `BridgeError::UpstreamStatus`
/// carrying the upstream `message` (4xx pass through the standard
/// envelope; 5xx bodies are redacted by the shared renderer in
/// error.rs). `note` stays per attempt (see rerank.rs).
fn provider_call_once<'a>(
    state: &'a ProxyState,
    target: &'a VideoTarget,
    method: reqwest::Method,
    url: &str,
    body: Option<&serde_json::Value>,
    request_id: &str,
    timeout: Option<Duration>,
) -> impl std::future::Future<Output = Result<serde_json::Value, aibp_gateway::BridgeError>> + 'a {
    let client = crate::http_client::client_for(target.conn.as_ref());
    let note = move |e: aibp_gateway::BridgeError| {
        crate::cooldown::note_failure(
            &state.runtime_status,
            &target.model_entry.id,
            target.model_entry.value.cooldown.as_ref(),
            e,
        )
    };
    // Gateway-owned headers go into the map first; the operator /
    // client set is merged on top and skips any name already there.
    // `RequestBuilder::header` APPENDS on a repeat name, so building
    // the map is what keeps a colliding operator header from putting
    // two values of e.g. `x-aibp-request-id` on the wire.
    let mut headers = axum::http::HeaderMap::new();
    if let Ok(v) = header::HeaderValue::from_str(&format!("Bearer {}", target.secret)) {
        headers.insert(header::AUTHORIZATION, v);
    }
    if let Ok(v) = header::HeaderValue::from_str(request_id) {
        headers.insert(header::HeaderName::from_static("x-aibp-request-id"), v);
    }
    // A provider header required on every call (submit and poll) — e.g.
    // Runway's mandatory `X-Runway-Version`. Applied unconditionally,
    // before the submit-only body/header block below.
    if let Some((name, value)) = target.provider.all_request_header() {
        if let (Ok(n), Ok(v)) = (
            name.parse::<header::HeaderName>(),
            header::HeaderValue::from_str(value),
        ) {
            headers.insert(n, v);
        }
    }
    if target.provider.submit_headers_async() && body.is_some() {
        // DashScope requires the async-mode header — it rejects
        // synchronous video-synthesis calls outright.
        headers.insert(
            header::HeaderName::from_static("x-dashscope-async"),
            header::HeaderValue::from_static("enable"),
        );
    }
    for (name, value) in &target.extra_headers {
        if !headers.contains_key(name) {
            headers.insert(name.clone(), value.clone());
        }
    }
    // Last, and overwriting — see the field's doc comment.
    target.forwarded_client.apply(&mut headers);

    let mut builder = client.request(method, url).headers(headers);
    if let Some(b) = body {
        builder = builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(aibp_gateway::json_body(b).expect("a serde_json::Value always serializes"));
    }
    if let Some(d) = timeout {
        builder = builder.timeout(d);
    }
    async move {
        let started = Instant::now();
        let resp = builder
            .send()
            .await
            .map_err(|e| note(crate::dispatch::reqwest_error_to_bridge(&e, started)))?;
        aibp_gateway::note_upstream_response(resp.headers());
        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| note(aibp_gateway::BridgeError::UpstreamDecode(e.to_string())))?;

        if !(200..300).contains(&status) {
            let message = parse_provider_error_message(&bytes);
            return Err(note(aibp_gateway::BridgeError::upstream_status(
                status, message,
            )));
        }

        serde_json::from_slice(&bytes).map_err(|e| {
            aibp_gateway::BridgeError::UpstreamDecode(format!(
                "invalid task response from upstream: {e}"
            ))
        })
    }
}

/// Poll the provider task for a decoded video id and reduce it to the
/// unified view. Shared by the two GET routes. Charset-guards the
/// decoded (attacker-suppliable) task id before interpolating it into
/// the upstream URL.
async fn poll_task(
    state: &ProxyState,
    target: &VideoTarget,
    task_id: &str,
    request_id: &str,
) -> Result<PollView, ProxyError> {
    crate::jobs::require_safe_upstream_id(task_id)?;
    let url = target.provider.poll_url(&target.base_url, task_id);
    let v = provider_call(state, target, reqwest::Method::GET, &url, None, request_id).await?;
    target.provider.parse_poll(&v)
}

/// Stream a Proxy-delivery provider's authenticated content endpoint back to
/// the caller with **constant memory**.
///
/// The gateway issues `GET <url>` with the provider bearer injected (the same
/// credential the submit used; it never reaches the client), then — crucially
/// — checks the upstream status BEFORE constructing any streaming body: a
/// non-2xx (403 expired/not-ready, 404, …) is read as a small body, mapped to
/// a typed [`ProxyError`], and returned as a JSON error envelope. It must
/// never be streamed back to the client labelled `video/mp4`.
