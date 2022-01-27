//! kind=aliyun_ai_guardrail guardrail dispatcher — calls Aliyun's AI
//! Guardrails product (AI 安全护栏, action `MultiModalGuard`) on chat
//! input and/or output and translates the returned `Data.Suggestion`
//! into a [`GuardrailVerdict`].
//!
//! AIBP-Cloud#1070.
//!
//! A DIFFERENT Aliyun product from `kind=aliyun_text_moderation`
//! (TextModerationPlus / Content Moderation): AI Guardrails is activated
//! and billed separately (commodity `lvwang_guardrail_public_cn`), its
//! check/block policies are configured in its own console, and — the
//! reason this kind exists — its calls appear in that console's call
//! records, which TextModerationPlus calls never do.
//!
//! API reference (action version 2022-03-02, RPC-style):
//! POST `https://green-cip.<region>.aliyuncs.com/`
//! Source: <https://help.aliyun.com/zh/document_detail/2932956.html>
//!
//! Wire shape:
//! ```text
//! // Request (form-urlencoded, RPC signature v1):
//! //   Action=MultiModalGuard&Version=2022-03-02&Service=query_security_check_pro
//! //   &ServiceParameters={"content":"...","sessionId":"...","chatId":"..."}&Signature=...
//! // Response (HTTP 200):
//! { "Code": 200, "Data": {
//!     "Detail": [ { "Type": "contentModeration", "Level": "none",
//!                   "Suggestion": "pass",
//!                   "Result": [ { "Label": "...", "Level": "none", ... } ] } ],
//!     "Suggestion": "pass" }, "RequestId": "..." }
//! ```
//!
//! Block decision: `Data.Suggestion == "block"`. The suggestion is
//! computed by Aliyun from the check/block policies configured in the AI
//! Guardrails console — there is no local risk threshold to configure.
//! `pass` / `watch` / `mask` all release the content; every detection
//! dimension (`Detail[].Type/Level/Suggestion`) is logged either way.
//! Per-dimension `Level` vocabularies differ (`none/low/medium/high` for
//! most dimensions, `S0`–`S3` for `sensitiveData`); the DP treats them
//! as opaque diagnostics, so an Aliyun vocabulary extension cannot break
//! a request.
//!
//! Service codes: the INPUT hook uses `query_security_check_pro`
//! (`query_security_check` at `service_level: "basic"`), the OUTPUT hook
//! `response_security_check_pro` / `response_security_check`.
//!
//! Streaming output is moderated incrementally via the windowed
//! [`StreamOutputPolicy`] in `aibp-proxy`'s `build_sse_stream`; each
//! window is sent with the stream's stable `provider_request_id` as both
//! the Aliyun `sessionId` (Aliyun concatenates the pieces of one
//! response for moderation) and `chatId` (correlates one Q/A round in
//! the console). `done` is deliberately not sent: the guardrail trait
//! has no end-of-stream signal, and Aliyun documents the field as
//! optional.
//!
//! The RPC v1 signature, error-code extraction, and failure buckets are
//! shared with the TextModerationPlus dispatcher (`crate::aliyun`).

use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{AliyunAiGuardrailConfig, GuardrailHookPoint};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use serde::Deserialize;

use crate::aliyun::{
    classify_body_error_code, extract_error_code, percent_encode, sign, AliyunFailure,
    ACS_REQUEST_ID_HEADER, MAX_ERROR_BODY_PARSE_BYTES,
};
use crate::call_error::{CallClock, CallFailure};
use crate::chunk::chunk_text;
use crate::{Guardrail, GuardrailVerdict, SegmentsOutcome, StreamOutputPolicy};

const ACTION: &str = "MultiModalGuard";
const API_VERSION: &str = "2022-03-02";

/// Per-call content cap (chars). Aliyun caps MultiModalGuard text checks
/// at 2 000 characters per call; matches the default streaming window.
const MAX_CONTENT_CHARS: usize = 2_000;

/// The `Service` code for one hook at one service tier. `basic` selects
/// the non-Pro services; anything else (including the default `pro`)
/// selects Pro — the config is validated upstream, so an unexpected
/// value failing toward Pro merely surfaces as an Aliyun-side 408/permission
/// error naming the service.
fn service_code(service_level: &str, output: bool) -> &'static str {
    match (service_level, output) {
        ("basic", false) => "query_security_check",
        ("basic", true) => "response_security_check",
        (_, false) => "query_security_check_pro",
        (_, true) => "response_security_check_pro",
    }
}

/// One Aliyun AI Guardrails row, materialised into a request-time
/// dispatcher.
pub struct AliyunAiGuardrail {
    row_name: String,
    /// Full endpoint base, no trailing slash (e.g.
    /// `https://green-cip.cn-shanghai.aliyuncs.com`).
    endpoint: String,
    region: String,
    access_key_id: String,
    access_key_secret: String,
    service_level: String,
    pub(crate) hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (from the outer `Guardrail`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook. Defaults `false` (fail-closed)
    /// so an Aliyun outage can't release unscanned model output.
    output_fail_open: bool,
    pub(crate) timeout: Duration,
    client: Arc<reqwest::Client>,

    // --- streaming-output controls (surfaced via stream_output_policy) ---
    stream_processing_mode: String,
    window_size: u32,
    window_overlap_size: u32,
    max_buffer_bytes: u64,
    on_buffer_exceeded: String,
}

impl AliyunAiGuardrail {
    pub fn new(
        row_name: impl Into<String>,
        cfg: &AliyunAiGuardrailConfig,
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
            service_level: cfg.service_level.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            client: Arc::new(client),
            stream_processing_mode: cfg.stream_processing_mode.clone(),
            window_size: cfg.window_size,
            window_overlap_size: cfg.window_overlap_size,
            max_buffer_bytes: cfg.max_buffer_bytes,
            on_buffer_exceeded: cfg.on_buffer_exceeded.clone(),
        }
    }

    /// Check one piece of text with the given service code, on the BLOB
    /// path — the `check_input` / `check_output` families, which have no
    /// mask write-back channel (they serve the mid-stream windows among
    /// others). A `mask` suggestion therefore maps to Block here:
    /// releasing the un-masked content would defeat the operator's
    /// Aliyun-side desensitization policy. The segment path
    /// ([`Self::moderate_segments`]) is where masking is honored.
    ///
    /// `session_id` (when set) is forwarded as both
    /// `ServiceParameters.sessionId` and `.chatId` so Aliyun correlates
    /// the windows of one streamed response into one console record.
    ///
    /// Content over the per-call cap is split and EVERY chunk submitted,
    /// never clipped: the blob text is assembled oldest-message-first, so
    /// truncating to the cap released the newest turn unscanned under a
    /// clean verdict (AIBP-Cloud#1381).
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
            Ok(reply) => {
                let blocked = matches!(reply.suggestion.as_str(), "block" | "mask");
                // Diagnostics land here, once, with the verdict known. A
                // block is what an operator traces back from a caller's
                // 422, so it logs at info (the default level); a clean
                // pass stays at debug.
                if blocked {
                    tracing::info!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_code = %diag.code,
                        aliyun_suggestion = %diag.suggestion,
                        aliyun_dimensions = %diag.dimensions_field(),
                        aliyun_labels = %diag.labels_field(),
                        "aliyun AI guardrail blocked content",
                    );
                } else {
                    tracing::debug!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_code = %diag.code,
                        aliyun_suggestion = %diag.suggestion,
                        aliyun_dimensions = %diag.dimensions_field(),
                        aliyun_labels = %diag.labels_field(),
                        "aliyun AI guardrail passed content",
                    );
                }
                match reply.suggestion.as_str() {
                    "block" => GuardrailVerdict::block(format!(
                        "aliyun AI guardrail: suggestion block (row: {})",
                        self.row_name
                    )),
                    // No write-back channel on this path — fail toward the
                    // policy (mask means "this must not go out as-is").
                    "mask" => GuardrailVerdict::block(format!(
                        "aliyun AI guardrail: content requires masking (row: {})",
                        self.row_name
                    )),
                    _ => GuardrailVerdict::Allow,
                }
            }
            Err(failure) => self.handle_failure(failure, &diag, fail_open),
        }
    }

    /// Segment-mode moderation: verdict plus positional mask write-back,
    /// serving `moderate_input_segments` / `moderate_output_segments`
    /// (the non-streaming bodies and the held-back tail of a streamed
    /// response — the paths that CAN rewrite content).
    ///
    /// One call on the joined text decides the verdict (same cost as the
    /// blob path). A non-streaming body is a single call, so the
    /// streaming-correlation parameters (`sessionId`/`chatId`) are not
    /// sent on this path. Only when Aliyun answers `mask` does more work
    /// happen:
    /// - a single segment (the common case — an assistant reply, a lone
    ///   user message) takes the joined call's `Ext.Desensitization`
    ///   directly;
    /// - multiple segments are re-checked one call per segment, because
    ///   MultiModalGuard takes ONE `content` string and returns ONE
    ///   desensitized text — there is no per-block alignment in a single
    ///   call the way Bedrock's content array gives (the re-calls keep
    ///   `masked[i]` aligned with `texts[i]` by construction).
    /// - `mask` with no usable `Desensitization` fails closed: the policy
    ///   said this content must not go out as-is, and there is nothing to
    ///   rewrite it with.
    async fn moderate_segments(&self, texts: &[String], output: bool) -> SegmentsOutcome {
        let service = service_code(&self.service_level, output);
        let fail_open = if output {
            self.output_fail_open
        } else {
            self.fail_open
        };
        let joined = texts.join("\n");
        if joined.is_empty() {
            return SegmentsOutcome::allow();
        }
        // Every cap-sized chunk of the joined text is submitted. Clipping
        // to the cap here scanned only the OLDEST 2 000 characters and
        // released the rest — including the newest turn — under a clean
        // verdict (AIBP-Cloud#1381).
        let mut scanned: Vec<ScannedChunk> = Vec::new();
        let mut needs_mask = false;
        for content in chunk_text(&joined, MAX_CONTENT_CHARS) {
            let (outcome, diag) = self.call(service, &content, None).await;
            let reply = match outcome {
                Ok(r) => r,
                Err(failure) => {
                    return SegmentsOutcome::from_verdict(
                        self.handle_failure(failure, &diag, fail_open),
                    )
                }
            };
            match reply.suggestion.as_str() {
                "block" => {
                    tracing::info!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_suggestion = %diag.suggestion,
                        aliyun_dimensions = %diag.dimensions_field(),
                        aliyun_labels = %diag.labels_field(),
                        "aliyun AI guardrail blocked content",
                    );
                    return SegmentsOutcome::from_verdict(GuardrailVerdict::block(format!(
                        "aliyun AI guardrail: suggestion block (row: {})",
                        self.row_name
                    )));
                }
                "mask" => {
                    tracing::info!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_dimensions = %diag.dimensions_field(),
                        aliyun_labels = %diag.labels_field(),
                        "aliyun AI guardrail masking content",
                    );
                    needs_mask = true;
                }
                _ => {
                    tracing::debug!(
                        guardrail_name = %self.row_name,
                        service,
                        aliyun_request_id = %diag.request_id,
                        aliyun_suggestion = %diag.suggestion,
                        aliyun_dimensions = %diag.dimensions_field(),
                        "aliyun AI guardrail passed content",
                    );
                }
            }
            scanned.push(ScannedChunk {
                content,
                reply,
                diag,
            });
        }
        if !needs_mask {
            return SegmentsOutcome::allow();
        }
        self.masked_segments(texts, service, fail_open, scanned)
            .await
    }

    /// Build the positionally-aligned masked replacements after the
    /// joined scan reported `mask`. See [`Self::moderate_segments`] for
    /// the single- vs multi-segment strategy.
    async fn masked_segments(
        &self,
        texts: &[String],
        service: &str,
        fail_open: bool,
        scanned: Vec<ScannedChunk>,
    ) -> SegmentsOutcome {
        let mut counts: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
        if let [only] = texts {
            // The joined text IS this one segment, and the split is
            // lossless, so the per-chunk replacements concatenate back
            // into the whole segment — no second round of calls.
            let mut masked = String::with_capacity(only.len());
            for chunk in &scanned {
                if chunk.reply.suggestion != "mask" {
                    masked.push_str(&chunk.content);
                    continue;
                }
                match chunk.reply.desensitization.as_deref() {
                    Some(d) if !d.is_empty() => {
                        for label in &chunk.diag.labels {
                            *counts.entry(label.clone()).or_insert(0) += 1;
                        }
                        masked.push_str(d);
                    }
                    _ => return self.mask_without_replacement(&chunk.diag),
                }
            }
            return SegmentsOutcome {
                verdict: GuardrailVerdict::Allow,
                masked: Some(vec![masked]),
                counts,
                monitor_hits: Vec::new(),
            };
        }
        // Multi-segment: chunks of the joined text straddle segment
        // boundaries, so re-scan each segment on its own for replacements
        // that line up with `texts[i]`. Each segment is itself chunked —
        // a segment over the cap must not lose its tail either.
        let mut masked: Vec<String> = Vec::with_capacity(texts.len());
