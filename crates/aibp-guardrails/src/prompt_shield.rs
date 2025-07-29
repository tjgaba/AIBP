//! kind=azure_content_safety guardrail dispatcher — calls Azure AI Content
//! Safety Prompt Shield on every chat request and translates the response
//! into a [`GuardrailVerdict`].
//!
//! PRD-09c §6 P1.
//!
//! API reference (2024-09-01):
//! POST `{endpoint}/contentsafety/text:shieldPrompt?api-version=2024-09-01`
//! Source: <https://learn.microsoft.com/en-us/azure/ai-services/content-safety/reference>
//!
//! Wire shape:
//! ```json
//! // Request
//! { "userPrompt": "...", "documents": [] }
//! // Response
//! { "userPromptAnalysis": { "attackDetected": bool }, "documentsAnalysis": [] }
//! ```
//!
//! The API caps `userPrompt` at 10 000 characters. Longer inputs are
//! auto-split on whitespace boundaries; the first chunk that returns
//! `attackDetected=true` short-circuits and produces a `Block` verdict.
//!
//! The cp-api decrypts the envelope-encrypted `api_key` at kine-projection
//! time so this module only handles plaintext keys. The key is never logged.
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `AzureContentSafetyConfig::output_fail_open` (default fail-closed) on the
//! OUTPUT hook, so an Azure outage can't release unscanned model output by
//! default:
//!
//! | API response                    | `fail_open` | Verdict                               |
//! |---------------------------------|-------------|---------------------------------------|
//! | `attackDetected=false` (all)    | n/a         | Allow                                 |
//! | `attackDetected=true` (any)     | n/a         | Block { reason }                      |
//! | timeout                         | true        | Bypass { "azure_cs_timeout" }         |
//! | timeout                         | false       | Block { "azure content safety …" }    |
//! | 429 Throttling                  | true        | Bypass { "azure_cs_throttled" }       |
//! | 429 Throttling                  | false       | Block { "azure content safety …" }    |
//! | 5xx / IO error                  | true        | Bypass { "azure_cs_5xx" }             |
//! | 5xx / IO error                  | false       | Block { "azure content safety …" }    |
//! | 4xx (non-429, e.g. 401/400/404) | true        | Bypass { "azure_cs_config_error" }    |
//! | 4xx (non-429, e.g. 401/400/404) | false       | Block { "azure content safety …" }    |

use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{AzureContentSafetyConfig, GuardrailHookPoint};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::call_error::{CallClock, CallFailure};
use crate::chunk::chunk_text;
use crate::{Guardrail, GuardrailVerdict};

/// Maximum characters per Prompt Shield API call. Azure CS enforces a
/// 10 000-char limit on `userPrompt`.
/// Source: <https://learn.microsoft.com/en-us/azure/ai-services/content-safety/reference>
const MAX_PROMPT_CHARS: usize = 10_000;

/// Path + query appended to the configured `endpoint`.
const SHIELD_PATH: &str = "/contentsafety/text:shieldPrompt?api-version=2024-09-01";

/// One Azure Content Safety Prompt Shield row, materialised into a
/// request-time dispatcher. Built once per snapshot from
/// [`AzureContentSafetyConfig`] + the outer `Guardrail` fields.
pub struct PromptShieldGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's static
    /// `name()` returns "azure_content_safety" so metric cardinality stays bounded.
    row_name: String,
    /// Endpoint with trailing slash stripped, e.g.
    /// `https://my-resource.cognitiveservices.azure.com`.
    endpoint: String,
    /// Plaintext subscription key (decrypted by cp-api before kine write).
    api_key: String,
    pub(crate) hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (`AzureContentSafetyConfig::
    /// output_fail_open`, default fail-closed). Kept separate so an Azure
    /// outage can't release unscanned model output by default.
    output_fail_open: bool,
    /// Call timeout. 0 ms in config → `Duration::ZERO` here, which
    /// `tokio::time::timeout` treats as "already elapsed"; callers that
    /// want no timeout should pass a very large value instead.
    pub(crate) timeout: Duration,
    /// Shared HTTP client. Pre-configured at construction time; kept in
    /// `Arc` so snapshot swaps don't drop a client mid-request.
    client: Arc<reqwest::Client>,
}

impl PromptShieldGuardrail {
    /// Build the dispatcher from a parsed [`AzureContentSafetyConfig`].
    /// Caller owns `row_name`, `hook_point`, and `fail_open` (they live
    /// on the outer `Guardrail` struct, not on the kind config).
    pub fn new(
        row_name: impl Into<String>,
        cfg: &AzureContentSafetyConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
    ) -> Self {
        // Per-call timeout is enforced via tokio::time::timeout in
        // call_api(); the connection layer is the shared one, so a pooled
        // connection expires before a hop in front of the service reaps it.
        let client = aibp_gateway::client_builder()
            .build()
            .expect("guardrail http client builds");
        Self {
            row_name: row_name.into(),
            // Strip trailing slash so we can always append SHIELD_PATH with
            // a leading slash without getting a double slash.
            endpoint: cfg.endpoint.trim_end_matches('/').to_owned(),
            api_key: cfg.api_key.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            client: Arc::new(client),
        }
    }

    /// Check `text` against Prompt Shield, splitting it into ≤10 000-char
    /// chunks. Returns `Block` on the first chunk where
    /// `attackDetected=true`; returns `Allow` when all chunks pass.
    async fn shield(&self, text: &str, fail_open: bool) -> GuardrailVerdict {
        for chunk in chunk_text(text, MAX_PROMPT_CHARS) {
            match self.call_api(&chunk).await {
                Ok(true) => {
                    return GuardrailVerdict::block(format!(
                        "azure content safety prompt shield detected attack (row: {})",
                        self.row_name
                    ));
                }
                Ok(false) => {} // clean — continue to next chunk
                Err(failure) => return self.handle_failure(failure, fail_open),
            }
        }
        GuardrailVerdict::Allow
    }

    /// POST to the Prompt Shield endpoint. Returns `Ok(true)` if any
    /// attack was detected, `Ok(false)` if the request is clean, `Err`
    /// if the call failed.
    async fn call_api(&self, user_prompt: &str) -> Result<bool, CallFailure<AcsFailure>> {
        let url = format!("{}{}", self.endpoint, SHIELD_PATH);
        let body = ShieldRequest {
            user_prompt,
            documents: &[],
        };

        let mut clock = CallClock::start(self.timeout);
        let future = self
            .client
            .post(&url)
            // Auth header: <https://learn.microsoft.com/en-us/azure/ai-services/content-safety/reference>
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
            // 4xx other than 429 — almost always a misconfiguration.
            // Log at error level (not warn): with fail_open=true this
            // silently bypasses the guardrail on every request until
            // the operator notices. A persistent error-level log is
            // the only signal they get.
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
                "azure content safety returned 4xx — check endpoint and api_key configuration",
            );
            return Err(clock.fail(AcsFailure::ConfigError));
        }

        let parsed: ShieldResponse = match clock.within(resp.json()).await {
            Ok(r) => r.map_err(|e| clock.fail_with(AcsFailure::ServerError, &e))?,
            Err(_) => return Err(clock.fail(AcsFailure::Timeout)),
        };
        let attacked = parsed.user_prompt_analysis.attack_detected
            || parsed.documents_analysis.iter().any(|d| d.attack_detected);
        Ok(attacked)
    }

    fn handle_failure(
        &self,
        failure: CallFailure<AcsFailure>,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let tag = failure.failure.bypass_tag();
        // ConfigError is already logged at error level in call_api(); skip
        // the generic warn here so operators see exactly one log line per
        // event and alert rules don't fire twice for the same failure.
        if !matches!(failure.failure, AcsFailure::ConfigError) {
            tracing::warn!(
                guardrail_name = %self.row_name,
