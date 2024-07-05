//! kind=openai_moderation guardrail dispatcher (#52) — calls the OpenAI
//! Moderation API and translates the result into a [`GuardrailVerdict`].
//! Detection-only: it blocks, never rewrites. Monitor-before-enforce comes
//! from the row's `enforcement_mode`.
//!
//! API reference:
//! POST `{endpoint}/moderations`, `Authorization: Bearer <key>`
//! Source: <https://platform.openai.com/docs/guides/moderation>
//!
//! Wire shape:
//! ```json
//! // Request
//! { "model": "omni-moderation-latest", "input": "..." }
//! // Response
//! { "results": [{ "flagged": bool,
//!                 "categories": { "violence": true, ... },
//!                 "category_scores": { "violence": 0.97, ... } }] }
//! ```
//!
//! Decision rule: with `category_thresholds` empty (the default), the
//! API's `flagged` boolean decides — the LiteLLM `openai_moderation`
//! baseline behavior. With thresholds configured, ONLY the listed
//! categories are enforced: a category blocks when its score reaches its
//! threshold, and the API's own `flagged` is ignored (LiteLLM has no
//! equivalent knob).
//!
//! The cp-api decrypts the envelope-encrypted `api_key` at kine-projection
//! time so this module only handles plaintext keys. The key is never
//! logged; block reasons carry category NAMES only, never matched content
//! (#153).
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `OpenaiModerationConfig::output_fail_open` (default fail-closed) on the
//! OUTPUT hook:
//!
//! | API response                    | `fail_open` | Verdict                                     |
//! |---------------------------------|-------------|---------------------------------------------|
//! | not flagged / under thresholds  | n/a         | Allow                                       |
//! | flagged / over a threshold      | n/a         | Block { reason }                            |
//! | timeout                         | true        | Bypass { "openai_moderation_timeout" }      |
//! | 429 Throttling                  | true        | Bypass { "openai_moderation_throttled" }    |
//! | 5xx / IO error                  | true        | Bypass { "openai_moderation_5xx" }          |
//! | 413, or size wording in the body | true       | Bypass { "openai_moderation_too_large" }    |
//! | 4xx (non-429, e.g. 401/400)     | true        | Bypass { "openai_moderation_config_error" } |
//! | any failure                     | false       | Block { "openai moderation unavailable …" } |

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{GuardrailHookPoint, OpenaiModerationConfig};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::call_error::{CallClock, CallFailure};
use crate::{Guardrail, GuardrailVerdict};

/// Default OpenAI API base (the config's `endpoint` overrides it).
const DEFAULT_ENDPOINT: &str = "https://api.openai.com/v1";

/// Path appended to the configured `endpoint`.
const MODERATIONS_PATH: &str = "/moderations";

/// One OpenAI Moderation row, materialised into a request-time dispatcher.
/// Built once per snapshot from [`OpenaiModerationConfig`] + the outer
/// `Guardrail` fields.
pub struct OpenaiModerationGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's static
    /// `name()` returns "openai_moderation" so metric cardinality stays
    /// bounded.
    row_name: String,
    /// Endpoint with trailing slash stripped.
    endpoint: String,
    /// Plaintext Bearer key (decrypted by cp-api before kine write).
    api_key: String,
    model: String,
    category_thresholds: BTreeMap<String, f64>,
    hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (default fail-closed).
    output_fail_open: bool,
    timeout: Duration,
    client: Arc<reqwest::Client>,
}

impl OpenaiModerationGuardrail {
    /// Build the dispatcher from a parsed [`OpenaiModerationConfig`].
    /// Caller owns `row_name`, `hook_point`, and `fail_open` (they live on
    /// the outer `Guardrail` struct, not on the kind config).
    pub fn new(
        row_name: impl Into<String>,
        cfg: &OpenaiModerationConfig,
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
            model: cfg.model.clone(),
            category_thresholds: cfg.category_thresholds.clone(),
            hook_point,
            fail_open,
            output_fail_open: cfg.output_fail_open,
            timeout: Duration::from_millis(cfg.timeout_ms as u64),
            client: Arc::new(client),
        }
    }

    fn hook_enabled(&self, hook: GuardrailHookPoint) -> bool {
        self.hook_point == GuardrailHookPoint::Both || self.hook_point == hook
    }

    /// Check `text` against the Moderation API and map the result to a
    /// verdict per the decision rule in the module docs.
    async fn moderate(&self, text: &str, fail_open: bool) -> GuardrailVerdict {
        match self.call_api(text).await {
            Ok(resp) => self.evaluate(&resp),
            Err(failure) => self.handle_failure(failure, fail_open),
        }
    }

    async fn call_api(
        &self,
        input: &str,
    ) -> Result<ModerationResponse, CallFailure<ModerationFailure>> {
        let url = format!("{}{}", self.endpoint, MODERATIONS_PATH);
        let body = ModerationRequest {
            model: &self.model,
            input,
        };

        let mut clock = CallClock::start(self.timeout);
        let future = self
            .client
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send();

        let resp = match clock.within(future).await {
            Err(_elapsed) => return Err(clock.fail(ModerationFailure::Timeout)),
            Ok(Err(e)) => return Err(clock.fail_with(ModerationFailure::IoError, &e)),
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());

        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(clock.fail(ModerationFailure::Throttled));
        }
        if status == reqwest::StatusCode::PAYLOAD_TOO_LARGE {
            return Err(clock.fail(ModerationFailure::TooLarge));
        }
        if status.is_server_error() {
            // A 5xx is normally an outage, but a Presidio-style analyzer
