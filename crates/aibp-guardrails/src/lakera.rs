//! kind=lakera guardrail dispatcher (#52) — screens content with Lakera
//! Guard and translates the result into a [`GuardrailVerdict`] or a
//! positional mask write-back.
//!
//! API reference:
//! POST `{endpoint}/v2/guard`, `Authorization: Bearer <key>`
//! Source: <https://docs.lakera.ai>
//!
//! Wire shape:
//! ```json
//! // Request
//! { "messages": [{"role": "user", "content": "..."}],
//!   "project_id": "project-...", "payload": true, "breakdown": true }
//! // Response
//! { "flagged": bool,
//!   "payload":   [{ "message_id": 0, "start": 5, "end": 21,
//!                   "detector_type": "pii/credit_card" }],
//!   "breakdown": [{ "detector_type": "prompt_attack", "detected": true }] }
//! ```
//!
//! Outcome classification mirrors LiteLLM's `lakera_ai_v2`:
//! - `flagged=false` → Allow.
//! - `flagged=true` with ONLY `pii/*` detectors detected → mask each
//!   detected span (offsets from `payload`) with `[MASKED <TYPE>]` and
//!   continue — honored on the segment path
//!   (`moderate_*_segments`); the blob path (`check_*`) has no mask
//!   write-back channel, so a maskable outcome maps to Block there
//!   (same contract as kind=bedrock ANONYMIZE).
//! - `flagged=true` with any non-PII detector (prompt injection,
//!   jailbreak, moderated content) → Block.
//!
//! The cp-api decrypts the envelope-encrypted `api_key` at kine-projection
//! time so this module only handles plaintext keys. The key is never
//! logged; block reasons carry detector NAMES only, never matched content
//! (#153).
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `LakeraConfig::output_fail_open` (default fail-closed) on the OUTPUT
//! hook:
//!
//! | API response                    | `fail_open` | Verdict                          |
//! |---------------------------------|-------------|----------------------------------|
//! | `flagged=false`                 | n/a         | Allow                            |
//! | `flagged=true`, PII-only        | n/a         | mask write-back (segment path)   |
//! | `flagged=true`, any non-PII     | n/a         | Block { reason }                 |
//! | timeout                         | true        | Bypass { "lakera_timeout" }      |
//! | 429 Throttling                  | true        | Bypass { "lakera_throttled" }    |
//! | 5xx / IO error                  | true        | Bypass { "lakera_5xx" }          |
//! | 413, or size wording in the body | true       | Bypass { "lakera_too_large" }    |
//! | 4xx (non-429, e.g. 401/400)     | true        | Bypass { "lakera_config_error" } |
//! | any failure                     | false       | Block { "lakera unavailable …" } |

use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{GuardrailHookPoint, LakeraConfig};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::call_error::{CallClock, CallFailure};
use crate::{Guardrail, GuardrailVerdict, SegmentsOutcome, StreamOutputPolicy};

/// Default Lakera Guard endpoint (the config's `endpoint` overrides it).
const DEFAULT_ENDPOINT: &str = "https://api.lakera.ai";

/// Path appended to the configured `endpoint`.
const GUARD_PATH: &str = "/v2/guard";

/// One Lakera row, materialised into a request-time dispatcher. Built once
/// per snapshot from [`LakeraConfig`] + the outer `Guardrail` fields.
pub struct LakeraGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's static
    /// `name()` returns "lakera" so metric cardinality stays bounded.
    row_name: String,
    /// Endpoint with trailing slash stripped.
    endpoint: String,
    /// Plaintext Bearer key (decrypted by cp-api before kine write).
    api_key: String,
    project_id: Option<String>,
    hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (default fail-closed).
    output_fail_open: bool,
    timeout: Duration,
    max_buffer_bytes: usize,
    on_buffer_exceeded_fail_open: bool,
    client: Arc<reqwest::Client>,
}

impl LakeraGuardrail {
    /// Build the dispatcher from a parsed [`LakeraConfig`]. Caller owns
    /// `row_name`, `hook_point`, and `fail_open` (they live on the outer
    /// `Guardrail` struct, not on the kind config).
    pub fn new(
        row_name: impl Into<String>,
        cfg: &LakeraConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
    ) -> Self {
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the guardrail service reaps them.
        let client = aibp_gateway::client_builder()
            .build()
            .expect("guardrail http client builds");
        Self {
            row_name: row_name.into(),
            endpoint: cfg
                .endpoint
                .as_deref()
                .unwrap_or(DEFAULT_ENDPOINT)
                .trim_end_matches('/')
                .to_owned(),
            api_key: cfg.api_key.clone(),
            project_id: cfg.project_id.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            max_buffer_bytes: usize::try_from(cfg.max_buffer_bytes).unwrap_or(usize::MAX),
            on_buffer_exceeded_fail_open: cfg.on_buffer_exceeded == "fail_open",
            client: Arc::new(client),
        }
    }

    fn hook_enabled(&self, hook: GuardrailHookPoint) -> bool {
        self.hook_point == GuardrailHookPoint::Both || self.hook_point == hook
    }

    /// POST the guard call. `messages` pairs each non-empty slot with its
    /// role; the response's `message_id` indexes into this array.
    async fn call_api(
        &self,
        messages: &[GuardMessage<'_>],
    ) -> Result<GuardResponse, CallFailure<LakeraFailure>> {
        let url = format!("{}{}", self.endpoint, GUARD_PATH);
        let body = GuardRequest {
            messages,
            project_id: self.project_id.as_deref(),
            // `payload` carries the span offsets masking needs; `breakdown`
            // carries the per-detector results the PII-only classification
            // needs. Always on — LiteLLM parity.
            payload: true,
            breakdown: true,
        };

        let mut clock = CallClock::start(self.timeout);
        let future = self
            .client
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send();

        let resp = match clock.within(future).await {
            Err(_elapsed) => return Err(clock.fail(LakeraFailure::Timeout)),
            Ok(Err(e)) => return Err(clock.fail_with(LakeraFailure::IoError, &e)),
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());

        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(clock.fail(LakeraFailure::Throttled));
        }
        if status == reqwest::StatusCode::PAYLOAD_TOO_LARGE {
            return Err(clock.fail(LakeraFailure::TooLarge));
        }
        if status.is_server_error() {
            return Err(clock.fail(LakeraFailure::ServerError));
        }
        if !status.is_success() {
            // 4xx other than 429 — almost always a misconfiguration
            // (bad api_key / project_id / endpoint). Error level: with
            // fail_open=true this silently bypasses the guardrail on every
            // request until the operator notices.
            let Ok(response_body) = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
            else {
                return Err(clock.fail(LakeraFailure::Timeout));
            };
            tracing::error!(
                guardrail_name = %self.row_name,
                http_status = status.as_u16(),
                response_body = %response_body,
                "lakera guard returned 4xx — check endpoint, api_key, and project_id configuration",
            );
            if crate::too_large::body_says_too_large(&response_body) {
                return Err(clock.fail(LakeraFailure::TooLarge));
            }
            return Err(clock.fail(LakeraFailure::ConfigError));
        }

        match clock.within(resp.json()).await {
            Ok(r) => r.map_err(|e| clock.fail_with(LakeraFailure::ServerError, &e)),
            Err(_) => Err(clock.fail(LakeraFailure::Timeout)),
        }
    }

    /// Blob-mode guard: one message, verdict only. Serves `check_input`/
    /// `check_output` — the families with no mask write-back channel — so
    /// a maskable (PII-only) outcome maps to Block there.
    async fn guard_blob(
        &self,
        role: &'static str,
        text: String,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let messages = [GuardMessage {
            role,
            content: &text,
        }];
        match self.call_api(&messages).await {
            Ok(resp) => match classify_response(&resp) {
                LakeraOutcome::Allow => GuardrailVerdict::Allow,
                LakeraOutcome::Block(detectors) => self.block_verdict(&detectors),
                LakeraOutcome::MaskPiiOnly(detectors) => GuardrailVerdict::block(format!(
                    "lakera guard detected PII ({}) (row: {})",
                    detectors.join(", "),
                    self.row_name
                )),
            },
            Err(failure) => self.handle_failure(failure, fail_open),
        }
    }

    /// Segment-mode guard: one message per non-empty text slot, verdict +
    /// positional mask write-back for PII-only detections.
    async fn guard_segments(
        &self,
        role: &'static str,
        texts: &[String],
        fail_open: bool,
    ) -> SegmentsOutcome {
        // Lakera rejects empty message content; send only non-empty slots
        // and keep a map from message position back to slot index so the
        // response's `message_id` lands on the right slot.
        let slot_of_message: Vec<usize> = texts
            .iter()
