//! kind=presidio guardrail dispatcher (#52) — PII detection +
//! anonymization by a customer-run Presidio.
//!
//! Two-step API (customer-run containers, no vendor secret):
//! - `POST {analyzer_url}/analyze` `{ text, language, entities?,
//!   score_threshold? }` → `[{ entity_type, start, end, score }]`
//! - `POST {anonymizer_url}/anonymize` `{ text, analyzer_results,
//!   anonymizers }` → `{ text, items: [{ entity_type, ... }] }`
//!
//! Source: <https://presidio.dataprivacystack.org/api-docs/api-docs.html>
//!
//! Decision rule (per-entity actions, same shape as `kind: "pii"`):
//! - any detected entity whose effective action is `block` → Block;
//! - otherwise detected entities (action `mask`) → anonymize the text
//!   with the configured operator and continue — honored on the segment
//!   path (`moderate_*_segments`); the blob path (`check_*`) has no mask
//!   write-back channel, so a maskable outcome maps to Block there (same
//!   contract as kind=bedrock ANONYMIZE);
//! - nothing detected → Allow.
//!
//! vs. the built-in `kind: "pii"`: Presidio adds NER/ML entities a regex
//! cannot express (`PERSON`, `LOCATION`, `NRP`, …) and selectable
//! anonymize operators (`replace`, `mask`, `hash`, `redact`). LiteLLM's
//! `presidio` guardrail is the behavior baseline (per-entity MASK/BLOCK,
//! `language`, skip-empty-text); operator selection is our superset —
//! LiteLLM always uses Presidio's default replace.
//!
//! Block reasons and telemetry counts carry entity type NAMES only, never
//! matched values (#153 / #932 no-leak criterion).
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the outer
//! `Guardrail::fail_open` on the INPUT hook and the independent
//! `PresidioConfig::output_fail_open` (default fail-closed) on the OUTPUT
//! hook:
//!
//! | API response                    | `fail_open` | Verdict                            |
//! |---------------------------------|-------------|------------------------------------|
//! | no entities                     | n/a         | Allow                              |
//! | entity with action=block        | n/a         | Block { reason }                   |
//! | entities, all action=mask       | n/a         | mask write-back (segment path)     |
//! | timeout                         | true        | Bypass { "presidio_timeout" }      |
//! | 429 Throttling                  | true        | Bypass { "presidio_throttled" }    |
//! | 5xx / IO error                  | true        | Bypass { "presidio_5xx" }          |
//! | 413, or spaCy's E088 in the body | true       | Bypass { "presidio_too_large" }    |
//! | 4xx (non-429, e.g. 400/404)     | true        | Bypass { "presidio_config_error" } |
//! | any failure                     | false       | Block { "presidio unavailable …" } |

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{GuardrailHookPoint, PresidioConfig};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::call_error::{CallClock, CallFailure};
use crate::pii::PiiAction;
use crate::{Guardrail, GuardrailVerdict, SegmentsOutcome, StreamOutputPolicy};

/// One Presidio row, materialised into a request-time dispatcher. Built
/// once per snapshot from [`PresidioConfig`] + the outer `Guardrail`
/// fields.
pub struct PresidioGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's static
    /// `name()` returns "presidio" so metric cardinality stays bounded.
    row_name: String,
    /// Analyzer base URL with trailing slash stripped.
    analyzer_url: String,
    /// Anonymizer base URL with trailing slash stripped.
    anonymizer_url: String,
    /// Entities to analyze for; empty → Presidio's full recognizer set.
    entities: Vec<String>,
    /// Per-entity action overrides (uppercased entity type → action).
    entity_actions: BTreeMap<String, PiiAction>,
    default_action: PiiAction,
    /// Anonymizer operator config for masked entities, pre-serialised.
    anonymizers: serde_json::Value,
    language: String,
    score_threshold: Option<f64>,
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

/// The anonymizer operator payload for one operator name. Presidio's
/// `/anonymize` takes `{"anonymizers": {"DEFAULT": { "type": ... }}}`;
/// unknown names are rejected at build time (`BuildError::InvalidValue`).
/// Source: <https://presidio.dataprivacystack.org/anonymizer/>
pub fn operator_config(operator: &str) -> Option<serde_json::Value> {
    match operator {
        // Presidio's default: replace the span with `<ENTITY_TYPE>`.
        "replace" => Some(serde_json::json!({ "type": "replace" })),
        "mask" => Some(serde_json::json!({
            "type": "mask",
            "masking_char": "*",
            "chars_to_mask": 512,
            "from_end": false,
        })),
        "hash" => Some(serde_json::json!({ "type": "hash", "hash_type": "sha256" })),
        "redact" => Some(serde_json::json!({ "type": "redact" })),
        _ => None,
    }
}

impl PresidioGuardrail {
    /// Build the dispatcher from a parsed [`PresidioConfig`]. Caller owns
    /// `row_name`, `hook_point`, and `fail_open`, and has already
    /// validated `default_action`, per-entity actions, and `operator`
    /// (build.rs maps bad values to `BuildError::InvalidValue`).
    /// `operator` is the [`operator_config`] payload; it applies to every
    /// masked entity via the anonymizer's `DEFAULT` slot.
    pub fn new(
        row_name: impl Into<String>,
        cfg: &PresidioConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        default_action: PiiAction,
        entity_actions: BTreeMap<String, PiiAction>,
        operator: serde_json::Value,
    ) -> Self {
        // Same connection-layer settings as every provider call: a bound
        // connect phase, TCP keepalive on, and pooled connections expired
        // before a hop in front of the guardrail service reaps them.
        let client = aibp_gateway::client_builder()
            .build()
            .expect("guardrail http client builds");
        Self {
            row_name: row_name.into(),
            analyzer_url: cfg.analyzer_url.trim_end_matches('/').to_owned(),
            anonymizer_url: cfg.anonymizer_url.trim_end_matches('/').to_owned(),
            entities: cfg
                .entities
                .iter()
                .map(|e| e.entity_type.to_uppercase())
                .collect(),
            entity_actions,
            default_action,
            anonymizers: serde_json::json!({ "DEFAULT": operator }),
            language: cfg.language.clone(),
            score_threshold: cfg.score_threshold,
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

    fn action_for(&self, entity_type: &str) -> PiiAction {
        self.entity_actions
            .get(&entity_type.to_uppercase())
            .copied()
            .unwrap_or(self.default_action)
    }

    /// `POST {analyzer_url}/analyze` for one text. Empty/whitespace-only
    /// text short-circuits to no results (Presidio 500s on it; LiteLLM
    /// skips it the same way).
    async fn analyze(
        &self,
        text: &str,
    ) -> Result<Vec<AnalyzerResult>, CallFailure<PresidioFailure>> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/analyze", self.analyzer_url);
        let body = AnalyzeRequest {
            text,
            language: &self.language,
            entities: (!self.entities.is_empty()).then_some(&self.entities),
            score_threshold: self.score_threshold,
        };
        let parsed: Vec<AnalyzerResult> = self.post_json(&url, &body).await?;
        Ok(parsed)
    }

    /// `POST {anonymizer_url}/anonymize` — rewrite `text` per
    /// `analyzer_results` with the configured operator.
    async fn anonymize(
        &self,
        text: &str,
        results: &[AnalyzerResult],
    ) -> Result<AnonymizeResponse, CallFailure<PresidioFailure>> {
        let url = format!("{}/anonymize", self.anonymizer_url);
        let body = AnonymizeRequest {
            text,
            analyzer_results: results,
            anonymizers: &self.anonymizers,
        };
        self.post_json(&url, &body).await
    }

    async fn post_json<B: Serialize, T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        body: &B,
    ) -> Result<T, CallFailure<PresidioFailure>> {
        let mut clock = CallClock::start(self.timeout);
        let future = self.client.post(url).json(body).send();
        let resp = match clock.within(future).await {
            Err(_elapsed) => return Err(clock.fail(PresidioFailure::Timeout)),
            Ok(Err(e)) => return Err(clock.fail_with(PresidioFailure::IoError, &e)),
            Ok(Ok(r)) => r,
        };
        clock.responded(resp.status());
        let status = resp.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(clock.fail(PresidioFailure::Throttled));
        }
        if status == reqwest::StatusCode::PAYLOAD_TOO_LARGE {
            return Err(clock.fail(PresidioFailure::TooLarge));
        }
        if status.is_server_error() {
            // A 5xx is normally an outage, but a Presidio-style analyzer
            // surfaces its NLP pipeline's own length ceiling as an
            // unhandled error here — read the body before deciding which
            // it was, so the operator is not sent after an outage that
            // is really a payload the deployment cannot take.
            let Ok(response_body) = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
            else {
                return Err(clock.fail(PresidioFailure::Timeout));
            };
            if crate::too_large::body_says_too_large(&response_body) {
                tracing::error!(
                    guardrail_name = %self.row_name,
                    http_status = status.as_u16(),
                    response_body = %response_body,
                    "presidio refused the payload for its size",
                );
                return Err(clock.fail(PresidioFailure::TooLarge));
            }
            return Err(clock.fail(PresidioFailure::ServerError));
        }
        if !status.is_success() {
            // 4xx other than 429 — almost always a misconfiguration
            // (bad URL path, unsupported language, malformed entity list).
            let Ok(response_body) = clock
                .within(crate::read_error_body_capped(resp, &self.row_name))
                .await
            else {
                return Err(clock.fail(PresidioFailure::Timeout));
            };
            tracing::error!(
                guardrail_name = %self.row_name,
                http_status = status.as_u16(),
                url = %url,
                response_body = %response_body,
                "presidio returned 4xx — check analyzer_url/anonymizer_url, language, and entities configuration",
            );
            if crate::too_large::body_says_too_large(&response_body) {
                return Err(clock.fail(PresidioFailure::TooLarge));
            }
            return Err(clock.fail(PresidioFailure::ConfigError));
        }
        match clock.within(resp.json()).await {
            Ok(r) => r.map_err(|e| clock.fail_with(PresidioFailure::ServerError, &e)),
            Err(_) => Err(clock.fail(PresidioFailure::Timeout)),
        }
    }

    /// Analyze one text and fold the entity hits into a decision.
    async fn decide(&self, text: &str) -> Result<TextDecision, CallFailure<PresidioFailure>> {
        let results = self.analyze(text).await?;
