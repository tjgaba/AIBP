//! `Guardrail` entity — content-policy hooks the DP runs on every
//! chat request. The control plane (cp-api) writes these to etcd at
//! `/aibp/<env>/guardrails/<uuid>`; the DP loads them on watch and
//! the `aibp-proxy::ProxyState::guardrail_index` resolves the
//! applicable chain per request.
//!
//! P0b added `enforcement_mode` and `direction` columns
//! to the CP `guardrails` table. P0c wires them to the kine payload
//! and adds the `GuardrailAttachment` row type (`/aibp/<env>/guardrail_attachments/<uuid>`).
//! The outer `Guardrail` struct accepts but defaults the three new fields
//! so old kine rows (written before P0c CP lands) still parse.
//!
//! Two run sites per request (matches `aibp-guardrails::Guardrail`):
//!   * `input`  — runs before bridge dispatch; a block here means the
//!     prompt never reaches the upstream.
//!   * `output` — runs after the upstream response lands; a block
//!     here means the response never reaches the caller.
//!
//! Production keeps both sides on by default. The `hook_point` field
//! lets operators narrow a rule to just one side (e.g. a PII regex
//! that's expensive to run on long outputs).
//!
//! Rule kinds:
//!
//!   * `keyword` — literal/regex blocklist; runs entirely in DP
//!     process. Configured via `keyword.patterns` (list of
//!     `{ kind: "literal" | "regex", value: "..." }`).
//!   * `bedrock` — calls AWS Bedrock's `ApplyGuardrail` on input
//!     and/or output. The DP signs the call with SigV4 and maps
//!     `GUARDRAIL_INTERVENED` to a block (PRD-09c §6.7).
//!   * `azure_content_safety` — calls Azure AI Content Safety Prompt
//!     Shield (`/contentsafety/text:shieldPrompt`). Detects jailbreak
//!     and indirect injection attacks. P1 (PRD-09c §6 P1).
//!   * `aliyun_text_moderation` — calls Aliyun's content-safety
//!     guardrail (`TextModerationPlus` on `green-cip.<region>.aliyuncs.com`).
//!     Risk-level moderation on input (`llm_query_moderation`) and output
//!     (`llm_response_moderation`).
//!   * `pii` — in-process sensitive-data detection + redaction
//!     (built-in detectors + custom regex, `mask`/`block`).
//!   * `lakera` — calls Lakera Guard `/v2/guard`; injection/jailbreak
//!     blocks, PII-only detections mask via returned offsets.
//!   * `openai_moderation` — calls the OpenAI Moderation API;
//!     detection-only block.
//!   * `presidio` — self-hosted Presidio analyze→anonymize; per-entity
//!     `mask`/`block` + selectable anonymize operator.
//!   * `custom` — operator-supplied script run in a sandboxed engine in the
//!     DP process; reaches a screening service that speaks its own protocol
//!     without a separate adapter deployment. Detection-only.
//!
//! See `aibp-guardrails/src/keyword.rs` for the runtime semantics
//! the snapshot is parsed into.

use serde::{Deserialize, Serialize};

use crate::resource::Resource;

/// What part of the request lifecycle a guardrail inspects.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum GuardrailHookPoint {
    /// Run on the request payload before the upstream call.
    Input,
    /// Run on the upstream response before the cache write + render.
    Output,
    /// Run on both input and output.
    #[default]
    Both,
}

/// Which messages of a request an input guardrail considers — its window.
/// What the guardrail reads inside the window depends on its kind.
///
/// IDE and agent clients replay the whole conversation on every call, so a
/// rule that matched once keeps matching for the rest of the session even
/// after the offending message is long past. `LatestTurn` narrows every
/// input hook — the block check and the masking pass alike — to the part
/// of the conversation the model has not answered yet.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GuardrailInputMessages {
    /// The window is the whole request: system, developer, user, assistant
    /// and tool messages alike.
    #[default]
    All,
    /// The window is only the messages after the last assistant message,
    /// with system and developer messages excluded — this turn's user
    /// messages together with the tool results answering them. That
    /// assistant message is looked for only before the request's final
    /// message other than a system or developer one, so a trailing
    /// assistant prefill stays inside the current turn. For a request
    /// carrying no assistant message, the window is the whole request
    /// apart from its system and developer messages. Messages the model has
    /// already replied to are neither screened nor rewritten.
    LatestTurn,
}

/// Literal or regular-expression pattern used by a keyword guardrail.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", content = "value", rename_all = "lowercase")]
pub enum KeywordPattern {
    /// Literal string to match.
    Literal(#[schemars(length(min = 1))] String),
    /// Regular expression pattern to match.
    Regex(#[schemars(length(min = 1))] String),
}

/// Config block for `kind: "keyword"`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct KeywordConfig {
    /// Blocklist patterns. An empty list is valid and allows every
    /// request, equivalent to `enabled: false`.
    pub patterns: Vec<KeywordPattern>,
}

/// AWS credentials for a Bedrock guardrail.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BedrockAWSCredentials {
    Static {
        /// AWS access key ID for static Bedrock guardrail credentials.
        #[schemars(length(min = 1))]
        access_key_id: String,
        /// AWS secret access key used to authenticate requests to Amazon
        /// Bedrock. The gateway does not log the plaintext value.
        #[schemars(length(min = 1))]
        secret_access_key: String,
        /// AWS session token that accompanies temporary access keys. The
        /// gateway does not log the plaintext value.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        session_token: Option<String>,
        /// ARN of an IAM role to assume with these credentials through
        /// `sts:AssumeRole`. The temporary credentials are refreshed before
        /// they expire. When the credentials already belong to this role,
        /// they are used as they are.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_arn: Option<String>,
        /// External ID the role's trust policy requires. Requires `role_arn`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        external_id: Option<String>,
        /// Session name for the assumed role. Requires `role_arn`. When
        /// omitted, the gateway generates one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_session_name: Option<String>,
    },
    /// A Bedrock API key, sent as a bearer token instead of a SigV4
    /// signature.
    ApiKey {
        /// Amazon Bedrock API key. The gateway does not log the plaintext
        /// value.
        #[schemars(length(min = 1))]
        api_key: String,
    },
    /// Credentials from the gateway's own AWS environment: environment
    /// variables, web identity (for example IRSA on EKS), the ECS
    /// container credentials endpoint, or the EC2 instance profile.
    /// Temporary credentials are refreshed before they expire.
    DefaultChain {
        /// ARN of an IAM role to assume with these credentials through
        /// `sts:AssumeRole`. The temporary credentials are refreshed before
        /// they expire. When the credentials already belong to this role,
        /// they are used as they are.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_arn: Option<String>,
        /// External ID the role's trust policy requires. Requires `role_arn`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        external_id: Option<String>,
        /// Session name for the assumed role. Requires `role_arn`. When
        /// omitted, the gateway generates one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(length(min = 1))]
        role_session_name: Option<String>,
    },
}

/// Per-guardrail latency policy for `kind: "bedrock"`. Serial mode waits
/// for the guardrail response; timed mode aborts at `timeout_ms` and applies
/// `fail_open`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum BedrockLatencyMode {
    Serial,
    Timed {
        /// Maximum time in milliseconds to wait for the Bedrock guardrail response.
        #[schemars(range(min = 100, max = 5000))]
        timeout_ms: u32,
    },
}

/// Config block for `kind: "azure_content_safety"`. Calls Azure AI
/// Content Safety Prompt Shield API to detect jailbreak and indirect
/// injection attacks.
///
/// The CP (cp-api) decrypts the envelope-encrypted `api_key` at kine-
/// projection time so the DP always holds plaintext in memory. The
/// key is never logged.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AzureContentSafetyConfig {
    /// Azure Cognitive Services resource endpoint, e.g.
    /// `https://my-resource.cognitiveservices.azure.com`.
    /// The gateway appends `/contentsafety/text:shieldPrompt?api-version=2024-09-01`.
    #[schemars(length(min = 1))]
    pub endpoint: String,
    /// Azure subscription key sent with the `Ocp-Apim-Subscription-Key` header. Decrypted before
    /// projection. Plaintext is held in memory only and is not logged.
    #[schemars(length(min = 1))]
    pub api_key: String,
    /// HTTP call timeout in milliseconds. A value of `0` triggers the timeout immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled (the default), an
    /// Azure outage blocks model output instead of releasing unscanned content.
    /// The input hook continues to use the top-level `fail_open` policy.
    #[serde(default)]
    pub output_fail_open: bool,
}

fn default_acs_timeout_ms() -> u32 {
    5_000
}

/// Config block for `kind: "azure_content_safety_text_moderation"`. Calls
/// Azure AI Content Safety `text:analyze` for category-severity and blocklist
/// moderation on input and/or output, including streaming output.
///
/// Reuses the P1 connection block (endpoint + api_key + timeout_ms). cp-api
/// projects only operator-set fields (omitempty), so every optional field
/// carries a serde default matching the cp-api validator's documented
/// default. Only `api_key` is a secret (decrypted by cp-api before kine
/// projection). Every other field travels in the clear.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AzureContentSafetyTextModerationConfig {
    /// Azure Cognitive Services resource endpoint. The gateway appends
    /// `/contentsafety/text:analyze?api-version=2024-09-01`.
    #[schemars(length(min = 1))]
    pub endpoint: String,
    /// Azure subscription key sent with the `Ocp-Apim-Subscription-Key` header. Plaintext is held in
    /// memory only and is not logged.
    #[schemars(length(min = 1))]
    pub api_key: String,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,

    // --- moderation parameters ---
    /// Severity scale used for Azure category scores. The four-level scale
    /// returns even severities; the eight-level scale returns every integer
    /// severity.
    #[serde(default = "default_acs_output_type")]
    pub output_type: String,
    /// Categories to analyze.
    #[serde(default = "default_acs_categories")]
    pub categories: Vec<String>,
    /// General severity threshold. A category at or above it blocks.
    #[serde(default = "default_acs_severity_threshold")]
    #[schemars(range(max = 7))]
    pub severity_threshold: u8,
    /// Per-category threshold overrides. These take precedence over the general threshold.
    #[serde(default)]
    pub severity_threshold_by_category: std::collections::BTreeMap<String, u8>,
    /// Azure CS blocklist names to match against.
    #[serde(default)]
    pub blocklist_names: Vec<String>,
    /// Forwarded to Azure's `haltOnBlocklistHit`.
    #[serde(default)]
    pub halt_on_blocklist_hit: bool,
    /// Input-hook text selection. The default scans user messages only; the
    /// alternate mode includes all message content. Ignored on the output hook.
    #[serde(default = "default_acs_text_source")]
    pub text_source: String,

    // --- streaming-output controls (consumed by aibp-proxy build_sse_stream) ---
    /// Streaming output moderation mode: sliding-window incremental release
    /// or whole-response hold-back.
    #[serde(default = "default_acs_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Sliding-window size in characters for window mode.
    #[serde(default = "default_acs_window_size")]
    #[schemars(range(min = 1, max = 10_000))]
    pub window_size: u32,
    /// Chars carried between windows so a span split across a boundary is still caught.
    #[serde(default = "default_acs_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies: in `buffer_full` mode, and in
    /// `window` mode wherever output is held whole (the whole stream on
    /// `/v1/messages` and `/v1/responses`, and tool-call arguments on
    /// `/v1/chat/completions`) and no output guardrail in the chain uses
    /// `buffer_full`, whose rows alone then set the cap. Counts assistant
    /// text, reasoning, and tool-call arguments; SSE and JSON framing is not
    /// counted.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
    /// Fail-open policy for the output hook. When disabled, an Azure outage does not release unscanned model output.
    #[serde(default)]
    pub output_fail_open: bool,
}

fn default_acs_output_type() -> String {
    "FourSeverityLevels".to_owned()
}

fn default_acs_categories() -> Vec<String> {
    vec![
        "Hate".to_owned(),
        "Sexual".to_owned(),
        "SelfHarm".to_owned(),
        "Violence".to_owned(),
    ]
}

fn default_acs_severity_threshold() -> u8 {
    2
}

fn default_acs_text_source() -> String {
    "concatenate_user_content".to_owned()
}

fn default_acs_stream_processing_mode() -> String {
    "window".to_owned()
}

fn default_acs_window_size() -> u32 {
    10_000
}

fn default_acs_window_overlap_size() -> u32 {
    256
}

fn default_acs_max_buffer_bytes() -> u64 {
    262_144
}

fn default_acs_on_buffer_exceeded() -> String {
    "fail_closed".to_owned()
}

/// Config block for `kind: "aliyun_text_moderation"`. Calls Aliyun's
/// content-safety guardrail (`TextModerationPlus`, action version
/// `2022-03-02`) on the `green-cip.<region>.aliyuncs.com` endpoint for
/// category-risk moderation on input and/or output (including streaming
/// output.
///
/// The input hook uses the `llm_query_moderation` service code, the
/// output hook `llm_response_moderation`. Aliyun grades each call with a
/// `RiskLevel` (`none`/`low`/`medium`/`high`). The DP blocks when the
/// returned level reaches `risk_level_threshold`.
///
/// Only `access_key_secret` is a secret (decrypted by cp-api before kine
/// projection. It is plaintext in DP memory only and never logged). Every other
/// field travels in the clear.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AliyunTextModerationConfig {
    /// Aliyun region the guardrail lives in, e.g. `cn-shanghai`. The gateway
    /// builds the endpoint `https://green-cip.<region>.aliyuncs.com`.
    #[schemars(length(min = 1))]
    pub region: String,
    /// Explicit endpoint override as a full URL with no trailing slash. When set, it takes precedence over `region`.
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub endpoint: Option<String>,
    /// Aliyun AccessKey ID.
    #[schemars(length(min = 1))]
    pub access_key_id: String,
    /// Aliyun AccessKey secret. Decrypted before projection. Plaintext is held
    /// in memory only and is not logged. Used to sign the request.
    #[schemars(length(min = 1))]
    pub access_key_secret: String,
    /// Minimum risk level that triggers a block. A returned level at or above
    /// this threshold blocks.
    #[serde(default = "default_aliyun_risk_level_threshold")]
    pub risk_level_threshold: String,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled, an Aliyun outage does not release unscanned model output.
    #[serde(default)]
    pub output_fail_open: bool,

    // --- streaming-output controls (consumed by aibp-proxy build_sse_stream) ---
    /// Streaming output moderation mode: sliding-window incremental release
    /// or whole-response hold-back.
    #[serde(default = "default_acs_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Sliding-window size in characters when window mode is used. Aliyun limits each `llm_response_moderation` call to 2,000 characters.
    #[serde(default = "default_aliyun_window_size")]
    #[schemars(range(min = 1, max = 2_000))]
    pub window_size: u32,
    /// Chars carried between windows so a span split across a boundary is still caught.
    #[serde(default = "default_aliyun_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies: in `buffer_full` mode, and in
    /// `window` mode wherever output is held whole (the whole stream on
    /// `/v1/messages` and `/v1/responses`, and tool-call arguments on
    /// `/v1/chat/completions`) and no output guardrail in the chain uses
    /// `buffer_full`, whose rows alone then set the cap. Counts assistant
    /// text, reasoning, and tool-call arguments; SSE and JSON framing is not
    /// counted.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

fn default_aliyun_risk_level_threshold() -> String {
    "high".to_owned()
}

/// Config block for `kind: "aliyun_ai_guardrail"`. Calls Aliyun's AI
/// Guardrails product (AI 安全护栏, action `MultiModalGuard`, version
/// `2022-03-02`) on the `green-cip.<region>.aliyuncs.com` endpoint for
/// policy-driven moderation on input and/or output (including streaming
/// output).
///
/// A DIFFERENT Aliyun product from `aliyun_text_moderation`
/// (TextModerationPlus / Content Moderation): AI Guardrails is activated,
/// billed, and policy-configured separately (commodity
/// `lvwang_guardrail_public_cn`), and its calls appear in the AI
/// Guardrails console. The input hook uses the `query_security_check_pro`
/// service code (`query_security_check` at `service_level: "basic"`), the
/// output hook `response_security_check_pro` / `response_security_check`.
///
/// Verdicts follow the returned `Data.Suggestion`, which Aliyun computes
/// from the check/block policies configured in its console — there is no
/// local risk threshold. `block` blocks; anything else passes (detection
/// detail lands in logs/telemetry).
///
/// Only `access_key_secret` is a secret (decrypted by cp-api before kine
/// projection. It is plaintext in DP memory only and never logged). Every
/// other field travels in the clear.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct AliyunAiGuardrailConfig {
    /// Aliyun region the guardrail lives in, e.g. `cn-shanghai`. The gateway
    /// builds the endpoint `https://green-cip.<region>.aliyuncs.com`.
    #[schemars(length(min = 1))]
    pub region: String,
    /// Explicit endpoint override as a full URL with no trailing slash. When set, it takes precedence over `region`.
    #[serde(default)]
    #[schemars(length(min = 1))]
    pub endpoint: Option<String>,
    /// Aliyun AccessKey ID.
    #[schemars(length(min = 1))]
    pub access_key_id: String,
    /// Aliyun AccessKey secret. Decrypted before projection. Plaintext is held
    /// in memory only and is not logged. Used to sign the request.
    #[schemars(length(min = 1))]
    pub access_key_secret: String,
    /// Which AI Guardrails service tier to call: `pro` uses
    /// `query_security_check_pro` / `response_security_check_pro`, `basic`
    /// uses `query_security_check` / `response_security_check`. Must match
    /// the tier activated on the Aliyun account.
    #[serde(default = "default_aliyun_aig_service_level")]
    pub service_level: String,
    /// HTTP call timeout in milliseconds. `fail_open` and `output_fail_open`
    /// govern the verdict when it elapses. A value of `0` triggers the timeout
    /// immediately.
    #[serde(default = "default_acs_timeout_ms")]
    #[schemars(range(max = 4_294_967_295u32))]
    pub timeout_ms: u32,
    /// Fail-open policy for the output hook. When disabled, an Aliyun outage does not release unscanned model output.
    #[serde(default)]
    pub output_fail_open: bool,

    // --- streaming-output controls (consumed by aibp-proxy build_sse_stream) ---
    /// Streaming output moderation mode: sliding-window incremental release
    /// or whole-response hold-back.
    #[serde(default = "default_acs_stream_processing_mode")]
    pub stream_processing_mode: String,
    /// Sliding-window size in characters when window mode is used. Aliyun limits each MultiModalGuard call to 2,000 characters of text.
    #[serde(default = "default_aliyun_window_size")]
    #[schemars(range(min = 1, max = 2_000))]
    pub window_size: u32,
    /// Chars carried between windows so a span split across a boundary is still caught.
    #[serde(default = "default_aliyun_window_overlap_size")]
    pub window_overlap_size: u32,
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies: in `buffer_full` mode, and in
    /// `window` mode wherever output is held whole (the whole stream on
    /// `/v1/messages` and `/v1/responses`, and tool-call arguments on
    /// `/v1/chat/completions`) and no output guardrail in the chain uses
    /// `buffer_full`, whose rows alone then set the cap. Counts assistant
    /// text, reasoning, and tool-call arguments; SSE and JSON framing is not
    /// counted.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

fn default_aliyun_aig_service_level() -> String {
    "pro".to_owned()
}

/// One built-in detector selection for `kind: "pii"`. The `type` names the
/// detector to enable; `action` optionally overrides the guardrail-level
/// `default_action` for this detector only.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PiiDetectorConfig {
    /// Built-in detector to enable for this PII guardrail entry.
    #[serde(rename = "type")]
    #[schemars(length(min = 1))]
    pub detector_type: String,
    /// Per-detector action override. Falls back to the guardrail's
    /// `default_action` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
}

/// One operator-supplied regex detector for `kind: "pii"`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PiiCustomPattern {
    /// Detector name surfaced in the mask token (`[<NAME>_REDACTED]`),
    /// telemetry counts, and block reasons. Never the matched value.
    #[schemars(length(min = 1, max = 64))]
    pub name: String,
    /// Regular expression AIBP compiles when building the guardrail chain.
    /// An invalid pattern makes AIBP log and skip the guardrail.
    ///
    /// When the expression declares at least one capture group, a `mask`
    /// action rewrites only the first capture group of each match and keeps
    /// the rest of the match unchanged. Use this to replace a value while
    /// preserving its surrounding key or label, for example
    /// `"version"\s*:\s*"([^"]*)"`. Without capture groups, the whole match
    /// is rewritten.
    #[schemars(length(min = 1))]
    pub regex: String,
    /// Per-pattern action override. Falls back to the guardrail's
    /// `default_action` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    /// Literal text that replaces the masked span, such as `***`. When
    /// omitted, the span is rewritten to `[<NAME>_REDACTED]`. An empty
    /// string removes the span. Only valid when the pattern's effective
    /// action is `mask`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(max = 256))]
    pub replacement: Option<String>,
}

/// Config block for `kind: "pii"`. Built-in sensitive-data detection and
/// redaction. AIBP evaluates built-in detectors and custom regex patterns
/// inside the gateway. Each detector can mask the matched span and let traffic
/// continue, or block the request or response according to the row's
/// `hook_point`.
///
/// `mask` rewrites each matched span to `[<DETECTOR>_REDACTED]` and lets the
/// request/response continue; `block` rejects with the standard 422
/// content-filter envelope. Matched values never appear in logs, telemetry,
/// or error envelopes — only detector names and match counts do.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PiiConfig {
    /// Built-in detectors to enable. The resource schema rejects unknown
    /// detector ids, so a typo cannot silently disable the policy.
    #[serde(default)]
    pub detectors: Vec<PiiDetectorConfig>,
    /// Operator-supplied regex detectors, evaluated after the built-ins.
    #[serde(default)]
    pub custom_patterns: Vec<PiiCustomPattern>,
    /// Action for detectors that do not set their own override.
    #[serde(default = "default_pii_action")]
    pub default_action: String,

    // --- streaming-output controls (consumed by aibp-proxy) ---
    // Masking a streamed response requires the whole response to be held
    // back (the mask spans chunk boundaries), so kind=pii always uses the
    // buffer_full policy on the output hook. These knobs mirror the ACS/
    // Aliyun buffer_full parameters.
    /// Max bytes of model-generated content held back from a streamed response
    /// before `on_buffer_exceeded` applies. Counts assistant text, reasoning,
    /// and tool-call arguments; SSE and JSON framing is not counted.
    #[serde(default = "default_acs_max_buffer_bytes")]
    #[schemars(range(min = 1))]
    pub max_buffer_bytes: u64,
    /// Buffer-overflow policy for streamed output when the buffer cap is hit.
    #[serde(default = "default_acs_on_buffer_exceeded")]
    pub on_buffer_exceeded: String,
}

fn default_pii_action() -> String {
    "mask".to_owned()
