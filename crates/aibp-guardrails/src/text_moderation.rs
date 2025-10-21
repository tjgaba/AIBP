//! kind=azure_content_safety_text_moderation guardrail dispatcher — calls
//! Azure AI Content Safety `text:analyze` on chat input and/or output and
//! translates the category-severity + blocklist result into a
//! [`GuardrailVerdict`].
//!
//! PRD-09c §6 P2 (#379).
//!
//! API reference (2024-09-01):
//! POST `{endpoint}/contentsafety/text:analyze?api-version=2024-09-01`
//! Source: <https://learn.microsoft.com/en-us/azure/ai-services/content-safety/reference>
//!
//! Wire shape:
//! ```json
//! // Request
//! { "text": "...", "categories": ["Hate","Sexual","SelfHarm","Violence"],
//!   "blocklistNames": [], "haltOnBlocklistHit": false,
//!   "outputType": "FourSeverityLevels" }
//! // Response
//! { "categoriesAnalysis": [ { "category": "Hate", "severity": 2 }, ... ],
//!   "blocklistsMatch": [ { "blocklistName": "...", "blocklistItemText": "..." } ] }
//! ```
//!
//! Block decision: a category whose `severity` reaches its threshold
//! (per-category override → general threshold → default 2), OR a
//! non-empty `blocklistsMatch`.
//!
//! Streaming output is moderated separately in `aibp-proxy`'s
//! `build_sse_stream` using the `stream_processing_mode` / `window_*`
//! config; this dispatcher only implements the non-streaming
//! `check_input` / `check_output` hooks.
//!
//! NOTE: the HTTP transport (the `AcsFailure` buckets, the fail-open
//! verdict mapping, the `Ocp-Apim-Subscription-Key` + tokio timeout call
//! shape) is duplicated from `prompt_shield.rs`. Extracting a shared
//! `azure_common` module is tracked as a follow-up so this slice stays
//! surgical (it does not touch the shipped P1 dispatcher). The text
//! splitting itself is no longer duplicated — it lives in `crate::chunk`,
//! the family-wide chokepoint (AIBP-Cloud#1382).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{AzureContentSafetyTextModerationConfig, GuardrailHookPoint};
use aibp_gateway::{ChatFormat, ChatResponse, Role};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::call_error::{CallClock, CallFailure};
use crate::chunk::chunk_text;
use crate::{Guardrail, GuardrailVerdict, StreamOutputPolicy};

/// Maximum characters per `text:analyze` call. Azure CS enforces a
/// 10 000-char limit on `text`.
const MAX_TEXT_CHARS: usize = 10_000;

/// Path + query appended to the configured `endpoint`.
const ANALYZE_PATH: &str = "/contentsafety/text:analyze?api-version=2024-09-01";

/// One Azure Content Safety Text Moderation row, materialised into a
/// request-time dispatcher.
pub struct TextModerationGuardrail {
    row_name: String,
    endpoint: String,
    api_key: String,
    pub(crate) hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (from the outer `Guardrail`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook. Defaults to `false`
    /// (fail-closed) so an Azure outage can't release unscanned model
    /// output — otherwise output moderation is defeated by a timeout.
    output_fail_open: bool,
    pub(crate) timeout: Duration,
    client: Arc<reqwest::Client>,

    // --- moderation parameters ---
    categories: Vec<String>,
    output_type: String,
    severity_threshold: u8,
    severity_threshold_by_category: BTreeMap<String, u8>,
    blocklist_names: Vec<String>,
    halt_on_blocklist_hit: bool,
    /// `concatenate_user_content` (default) scans only user messages on
    /// the input hook; `concatenate_all_content` scans every message.
    /// Ignored on the output hook (always the assistant message).
    text_source: String,

    // --- streaming-output controls (surfaced via stream_output_policy;
    // consumed by aibp-proxy's build_sse_stream) ---
    stream_processing_mode: String,
    window_size: u32,
    window_overlap_size: u32,
    max_buffer_bytes: u64,
    on_buffer_exceeded: String,
}

impl TextModerationGuardrail {
    pub fn new(
        row_name: impl Into<String>,
        cfg: &AzureContentSafetyTextModerationConfig,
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
            endpoint: cfg.endpoint.trim_end_matches('/').to_owned(),
            api_key: cfg.api_key.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            client: Arc::new(client),
            categories: cfg.categories.clone(),
            output_type: cfg.output_type.clone(),
            severity_threshold: cfg.severity_threshold,
            severity_threshold_by_category: cfg.severity_threshold_by_category.clone(),
            blocklist_names: cfg.blocklist_names.clone(),
            halt_on_blocklist_hit: cfg.halt_on_blocklist_hit,
            text_source: cfg.text_source.clone(),
            stream_processing_mode: cfg.stream_processing_mode.clone(),
            window_size: cfg.window_size,
            window_overlap_size: cfg.window_overlap_size,
            max_buffer_bytes: cfg.max_buffer_bytes,
            on_buffer_exceeded: cfg.on_buffer_exceeded.clone(),
        }
    }

    /// Scan `text` in ≤10 000-char chunks. Returns `Block` on the first
    /// chunk that crosses a category threshold or hits a blocklist;
    /// `Allow` when every chunk is clean; the fail-open mapping on error.
    async fn scan(&self, text: &str, fail_open: bool) -> GuardrailVerdict {
        for chunk in chunk_text(text, MAX_TEXT_CHARS) {
            match self.analyze(&chunk).await {
                Ok(resp) => {
                    if let Some(reason) = self.violation_reason(&resp) {
                        return GuardrailVerdict::block(reason);
                    }
                }
                Err(failure) => return self.handle_failure(failure, fail_open),
            }
        }
        GuardrailVerdict::Allow
    }

    /// POST one chunk to `text:analyze` and return the parsed result.
    async fn analyze(&self, text: &str) -> Result<AnalyzeResponse, CallFailure<AcsFailure>> {
        let url = format!("{}{}", self.endpoint, ANALYZE_PATH);
        let body = AnalyzeRequest {
            text,
            categories: &self.categories,
            blocklist_names: &self.blocklist_names,
            halt_on_blocklist_hit: self.halt_on_blocklist_hit,
            output_type: &self.output_type,
        };

        let mut clock = CallClock::start(self.timeout);
        let future = self
            .client
            .post(&url)
            .header("Ocp-Apim-Subscription-Key", &self.api_key)
            .json(&body)
            .send();

        let resp = match clock.within(future).await {
            Err(_elapsed) => return Err(clock.fail(AcsFailure::Timeout)),
            Ok(Err(e)) => return Err(clock.fail_with(AcsFailure::IoError, &e)),
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());

        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(clock.fail(AcsFailure::Throttled));
        }
        if status.is_server_error() {
            return Err(clock.fail(AcsFailure::ServerError));
        }
        if !status.is_success() {
            let Ok(response_body) = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
            else {
                return Err(clock.fail(AcsFailure::Timeout));
            };
            tracing::error!(
                guardrail_name = %self.row_name,
                http_status = status.as_u16(),
                response_body = %response_body,
                "azure content safety text:analyze returned 4xx — check endpoint and api_key configuration",
            );
            return Err(clock.fail(AcsFailure::ConfigError));
        }

        match clock.within(resp.json::<AnalyzeResponse>()).await {
            Ok(r) => r.map_err(|e| clock.fail_with(AcsFailure::ServerError, &e)),
            Err(_) => Err(clock.fail(AcsFailure::Timeout)),
        }
    }

    /// Apply the threshold + blocklist policy to one analyze response.
    /// Returns the block reason, or `None` when the chunk is clean.
    fn violation_reason(&self, resp: &AnalyzeResponse) -> Option<String> {
        for cat in &resp.categories_analysis {
            let threshold = self
                .severity_threshold_by_category
                .get(&cat.category)
                .copied()
                .unwrap_or(self.severity_threshold);
            if cat.severity >= threshold {
                return Some(format!(
                    "azure content safety: {} severity {} >= threshold {} (row: {})",
                    cat.category, cat.severity, threshold, self.row_name
                ));
            }
        }
        if let Some(first) = resp.blocklists_match.first() {
            return Some(format!(
                "azure content safety: blocklist {:?} matched (row: {})",
                first.blocklist_name, self.row_name
            ));
        }
        None
    }

    fn handle_failure(
        &self,
        failure: CallFailure<AcsFailure>,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let tag = failure.failure.bypass_tag();
        if !matches!(failure.failure, AcsFailure::ConfigError) {
            tracing::warn!(
                guardrail_name = %self.row_name,
                failure = ?failure.failure,
