//! kind=aliyun_text_moderation guardrail dispatcher — calls Aliyun's
//! content-safety guardrail (`TextModerationPlus`) on chat input and/or
//! output and translates the returned `RiskLevel` into a
//! [`GuardrailVerdict`].
//!
//! Issue #603.
//!
//! API reference (action version 2022-03-02, RPC-style):
//! POST `https://green-cip.<region>.aliyuncs.com/`
//! Source: <https://help.aliyun.com/zh/document_detail/2671445.html>
//!
//! Wire shape:
//! ```text
//! // Request (form-urlencoded, RPC signature v1):
//! //   Action=TextModerationPlus&Version=2022-03-02&Service=llm_query_moderation
//! //   &ServiceParameters={"content":"...","sessionId":"..."}&Signature=...
//! // Response (HTTP 200):
//! { "Code": 200, "Data": { "RiskLevel": "high|medium|low|none",
//!   "Result": [ { "Label": "..." } ] }, "RequestId": "..." }
//! ```
//!
//! `Code` is typed inconsistently and the difference matters: on HTTP 200
//! it is an integer (`200`, or a business error such as `400` "service is
//! invalid"), but on an HTTP error it is a symbolic string
//! (`"InvalidAccessKeyId.NotFound"`). Only the HTTP-200 shape is
//! deserialized as [`AliyunResponse`]; the error shape is logged as a raw
//! capped body.
//!
//! Block decision: the returned `RiskLevel` rank (none<low<medium<high)
//! reaches the configured `risk_level_threshold`.
//!
//! Service codes: the INPUT hook uses `llm_query_moderation`, the OUTPUT
//! hook `llm_response_moderation`.
//!
//! There is no official Aliyun Rust SDK, so the RPC signature (v1,
//! HMAC-SHA1) is hand-rolled below. v1 is used over v3 because its
//! canonicalization is unambiguous for RPC-style products and is pinned
//! by a known-vector unit test.
//!
//! Streaming output is moderated incrementally via the windowed
//! [`StreamOutputPolicy`] in `aibp-proxy`'s `build_sse_stream`; each
//! window is sent with the stream's stable `provider_request_id` as the
//! Aliyun `sessionId` so Aliyun correlates the chunks of one response.

use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{AliyunTextModerationConfig, GuardrailHookPoint};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use base64::Engine as _;
use hmac::{Hmac, Mac};
use serde::Deserialize;
use sha1::Sha1;

use crate::call_error::{CallClock, CallFailure};
use crate::chunk::chunk_text;
use crate::{Guardrail, GuardrailVerdict, StreamOutputPolicy};

type HmacSha1 = Hmac<Sha1>;

const ACTION: &str = "TextModerationPlus";
const API_VERSION: &str = "2022-03-02";
const SERVICE_INPUT: &str = "llm_query_moderation";
const SERVICE_OUTPUT: &str = "llm_response_moderation";

/// Per-call content cap (chars). Aliyun caps `llm_query_moderation` at
/// 2 000 and `llm_response_moderation` at 5 000; 2 000 is the safe shared
/// bound and matches the default streaming window. It bounds one CALL,
/// not one request — longer text is split across calls, never clipped
/// (see `crate::chunk`).
const MAX_CONTENT_CHARS: usize = 2_000;

/// One Aliyun Text Moderation row, materialised into a request-time
/// dispatcher.
pub struct AliyunTextModerationGuardrail {
    row_name: String,
    /// Full endpoint base, no trailing slash (e.g.
    /// `https://green-cip.cn-shanghai.aliyuncs.com`).
    endpoint: String,
    region: String,
    access_key_id: String,
    access_key_secret: String,
    pub(crate) hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (from the outer `Guardrail`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook. Defaults `false` (fail-closed)
    /// so an Aliyun outage can't release unscanned model output.
    output_fail_open: bool,
    /// Minimum returned risk rank that blocks (none=0 … high=3).
    threshold_rank: u8,
    pub(crate) timeout: Duration,
    client: Arc<reqwest::Client>,

    // --- streaming-output controls (surfaced via stream_output_policy) ---
    stream_processing_mode: String,
    window_size: u32,
    window_overlap_size: u32,
    max_buffer_bytes: u64,
    on_buffer_exceeded: String,
}

impl AliyunTextModerationGuardrail {
    pub fn new(
        row_name: impl Into<String>,
        cfg: &AliyunTextModerationConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
    ) -> Self {
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the guardrail service reaps them.
        let client = aibp_gateway::client_builder()
            .build()
            .expect("guardrail http client builds");
        let endpoint = cfg
            .endpoint
            .clone()
            .unwrap_or_else(|| format!("https://green-cip.{}.aliyuncs.com", cfg.region));
        Self {
            row_name: row_name.into(),
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            region: cfg.region.clone(),
            access_key_id: cfg.access_key_id.clone(),
            access_key_secret: cfg.access_key_secret.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            threshold_rank: risk_rank(&cfg.risk_level_threshold),
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            client: Arc::new(client),
            stream_processing_mode: cfg.stream_processing_mode.clone(),
            window_size: cfg.window_size,
            window_overlap_size: cfg.window_overlap_size,
            max_buffer_bytes: cfg.max_buffer_bytes,
            on_buffer_exceeded: cfg.on_buffer_exceeded.clone(),
        }
    }

    /// Moderate one piece of text with the given service code. `session_id`
    /// (when set) is forwarded as `ServiceParameters.sessionId` so Aliyun
    /// correlates the chunks of one streamed response.
    ///
    /// Aliyun caps content per call, so text over the cap is split and
    /// EVERY chunk is submitted — the first one that reaches the risk
    /// threshold blocks the request. It is deliberately not truncated:
    /// the text is assembled oldest-message-first, so clipping to the cap
    /// dropped the newest turn — the one actually being screened — and
    /// released it under a clean verdict (AIBP-Cloud#1381).
    async fn moderate(
        &self,
        service: &str,
        text: &str,
        session_id: Option<&str>,
        fail_open: bool,
    ) -> GuardrailVerdict {
        for content in chunk_text(text, MAX_CONTENT_CHARS) {
            match self
                .moderate_chunk(service, &content, session_id, fail_open)
                .await
            {
                GuardrailVerdict::Allow => continue,
                // Block or Bypass: strictest-wins, and there is no point
                // burning provider calls on the rest of the request.
                verdict => return verdict,
            }
        }
        GuardrailVerdict::Allow
    }

    /// One provider call over one already-bounded chunk.
    async fn moderate_chunk(
        &self,
        service: &str,
        content: &str,
        session_id: Option<&str>,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let (outcome, diag) = self.call(service, content, session_id).await;
        match outcome {
            Ok(level) => {
                let blocked = risk_rank(&level) >= self.threshold_rank;
                // The upstream diagnostics land here, once, with the
                // verdict known — rather than at each exit of `call()`,
                // which can't see it. A block is what an operator traces
                // back from a caller's 422, so it logs at info (the
                // default level); a clean pass would be one line per
                // request, so it stays at debug.
                if blocked {
                    tracing::info!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_code = %diag.code,
                        aliyun_risk_level = %diag.risk_level,
                        aliyun_labels = %diag.labels_field(),
                        "aliyun text moderation blocked content",
                    );
                } else {
                    tracing::debug!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_code = %diag.code,
                        aliyun_risk_level = %diag.risk_level,
                        aliyun_labels = %diag.labels_field(),
                        "aliyun text moderation passed content",
                    );
                }
                if blocked {
                    GuardrailVerdict::block(format!(
                        "aliyun text moderation: risk level {} >= threshold (row: {})",
                        level, self.row_name
                    ))
                } else {
                    GuardrailVerdict::Allow
                }
            }
            Err(failure) => self.handle_failure(failure, &diag, fail_open),
        }
    }

    /// Sign + POST one `TextModerationPlus` call; return the response
    /// `RiskLevel` (lowercased, `"none"` when absent) alongside whatever
    /// upstream diagnostics the call yielded.
    ///
    /// Diagnostics come back on BOTH arms on purpose: the failure arms are
    /// exactly the ones an operator needs `aliyun_request_id` for, and
    /// returning them rather than logging in place lets the one call site
    /// log once with the verdict attached (AIBP-Cloud#1060).
    async fn call(
        &self,
        service: &str,
        content: &str,
        session_id: Option<&str>,
    ) -> (
        Result<String, CallFailure<AliyunFailure>>,
        AliyunDiagnostics,
    ) {
        let mut svc_params = serde_json::Map::new();
        svc_params.insert(
            "content".into(),
            serde_json::Value::String(content.to_owned()),
        );
        if let Some(sid) = session_id {
            if !sid.is_empty() {
                svc_params.insert(
                    "sessionId".into(),
                    serde_json::Value::String(sid.to_owned()),
                );
            }
        }
        let service_parameters = serde_json::Value::Object(svc_params).to_string();

        let nonce = uuid::Uuid::new_v4().to_string();
        let timestamp = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();

        // Common + business params. BTreeMap keeps them sorted by key, which
        // is exactly the canonicalization order the v1 signature requires.
        let mut params: std::collections::BTreeMap<&str, String> =
            std::collections::BTreeMap::new();
        params.insert("AccessKeyId", self.access_key_id.clone());
        params.insert("Action", ACTION.to_owned());
        params.insert("Format", "JSON".to_owned());
        params.insert("RegionId", self.region.clone());
        params.insert("Service", service.to_owned());
        params.insert("ServiceParameters", service_parameters);
        params.insert("SignatureMethod", "HMAC-SHA1".to_owned());
        params.insert("SignatureNonce", nonce);
        params.insert("SignatureVersion", "1.0".to_owned());
        params.insert("Timestamp", timestamp);
        params.insert("Version", API_VERSION.to_owned());

        let signature = sign(&params, &self.access_key_secret);

        // Body = signed params + Signature, form-urlencoded (RFC3986 — the
        // same encoding used to build the signature, so the server re-derives
        // an identical StringToSign).
        let mut body = String::new();
        for (k, v) in &params {
            if !body.is_empty() {
                body.push('&');
            }
            body.push_str(k);
            body.push('=');
            body.push_str(&percent_encode(v));
        }
        body.push_str("&Signature=");
        body.push_str(&percent_encode(&signature));

        let mut clock = CallClock::start(self.timeout);
        let future = self
            .client
            .post(format!("{}/", self.endpoint))
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept", "application/json")
            .body(body)
            .send();

        // No response means no diagnostics to report: an id Aliyun never
        // sent can't be invented. `request_id` stays empty and the failure
        // bucket carries the whole story.
        let resp = match clock.within(future).await {
            Err(_elapsed) => {
                return (
                    Err(clock.fail(AliyunFailure::Timeout)),
                    AliyunDiagnostics::default(),
                )
            }
            Ok(Err(e)) => {
                return (
                    Err(clock.fail_with(AliyunFailure::IoError, &e)),
                    AliyunDiagnostics::default(),
                )
            }
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());

        // Read the id off the headers up front: it survives every path
        // below, including the ones where the body is unusable.
        let mut diag = AliyunDiagnostics::from_headers(resp.headers());

        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return (Err(clock.fail(AliyunFailure::Throttled)), diag);
        }
        if status.is_server_error() {
            return (Err(clock.fail(AliyunFailure::ServerError)), diag);
        }
        if !status.is_success() {
            // Report the provider's error CODE (e.g. `InvalidAccessKeyId.NotFound`)
            // — a bare status can't tell a wrong access key from a wrong
            // region/endpoint (#773). Only the code: an RPC-layer error body is
            // untrusted free text that can quote the request back at us. A wrong
            // access-key SECRET answers `SignatureDoesNotMatch` with the whole
            // StringToSign in `Message`, which embeds our percent-encoded
            // `ServiceParameters` — i.e. the caller's prompt, plus the AccessKey
            // id. Logging the raw body therefore leaked every moderated prompt
            // the moment someone fanned an access key wrong. `Code` is a symbolic
            // error class from a closed vocabulary and structurally cannot carry
            // request content, so it is the only field taken (#153).
            //
