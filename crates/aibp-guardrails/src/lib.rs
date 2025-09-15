//! aibp-guardrails — pluggable content-policy hooks.
//!
//! Two phases per request (spec §6):
//! - **input**: runs after auth + rate-limit but before bridge dispatch
//!   so a blocked prompt never reaches the upstream. A block here also
//!   short-circuits the cache write — no point storing a refusal.
//! - **output**: runs after the upstream response lands, before the
//!   cache write and the JSON render. Lets policies inspect the
//!   model's text and refuse if it crosses a line.
//!
//! Implementations:
//! - [`KeywordBlocklist`] — case-insensitive literal or regex patterns.
//! - [`GuardrailChain`] — composes multiple guardrails; first
//!   [`GuardrailVerdict::Block`] short-circuits.
//! - [`GuardrailIndex`] — P0c: resolves the per-request chain from a
//!   snapshot of guardrail definitions + attachment rows.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

#[cfg(feature = "aliyun-text-moderation")]
mod aliyun;
#[cfg(feature = "aliyun-text-moderation")]
mod aliyun_ai_guardrail;
mod audit;
#[cfg(feature = "bedrock")]
mod bedrock;
mod build;
mod call_error;
mod chain;
#[cfg(any(feature = "azure-content-safety", feature = "aliyun-text-moderation"))]
mod chunk;
mod custom;
mod index;
mod keyword;
#[cfg(feature = "lakera")]
mod lakera;
#[cfg(feature = "openai-moderation")]
mod openai_moderation;
mod pii;
#[cfg(feature = "presidio")]
mod presidio;
#[cfg(feature = "azure-content-safety")]
mod prompt_shield;
mod semantic;
#[cfg(feature = "azure-content-safety")]
mod text_moderation;
mod too_large;

use aibp_core::models::GuardrailMonitorHit;
use aibp_gateway::{ChatFormat, ChatMessage, ChatResponse, Role};
use async_trait::async_trait;

/// Max bytes of an upstream guardrail-provider error body to echo into a log
/// line. Mirrors nginx's single-error-line cap (`NGX_MAX_ERROR_STR` = 2048) so
/// a verbose HTML error page or stack trace can't blow up the log.
pub(crate) const MAX_ERROR_BODY_LOG_BYTES: usize = 2048;

/// Truncate a guardrail-provider error body for logging: at most
/// [`MAX_ERROR_BODY_LOG_BYTES`] bytes, cut on a UTF-8 char boundary so a
/// multi-byte character is never split. Returned verbatim otherwise — the
/// whole point is to surface the provider's actual reason (e.g. Aliyun's
/// `InvalidAccessKeyId.NotFound`) that a bare status code hides.
pub(crate) fn truncate_error_body_for_log(body: &str) -> &str {
    if body.len() <= MAX_ERROR_BODY_LOG_BYTES {
        return body;
    }
    let mut end = MAX_ERROR_BODY_LOG_BYTES;
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    &body[..end]
}

/// Read a guardrail provider's error-response body for logging, stopping once
/// [`MAX_ERROR_BODY_LOG_BYTES`] have arrived. We only ever log a snippet, so a
/// broken provider returning a huge 4xx body can't make us buffer the whole
/// thing. Reads chunk-by-chunk and gives up on the first read error — this is
/// best-effort diagnostics on a path that's already returning an error.
#[cfg(any(
    feature = "azure-content-safety",
    feature = "aliyun-text-moderation",
    feature = "lakera",
    feature = "openai-moderation",
    feature = "presidio",
))]
pub(crate) async fn read_error_body_capped(mut resp: reqwest::Response, row: &str) -> String {
    truncate_error_body_for_log(&read_body_capped(&mut resp, MAX_ERROR_BODY_LOG_BYTES, row).await)
        .to_owned()
}

/// Read at most `cap` bytes of a response body, chunk by chunk, giving up on
/// the first read error. The error is logged rather than returned: callers
/// carry on with the bytes read so far.
///
/// Split out from [`read_error_body_capped`] because a caller that PARSES the
/// body needs a different budget from one that logs a snippet of it: a snippet
/// can stop anywhere, whereas a truncated body may simply not contain the field
/// being looked for. See `aliyun::MAX_ERROR_BODY_PARSE_BYTES`.
pub(crate) async fn read_body_capped(
    resp: &mut reqwest::Response,
    cap: usize,
    row: &str,
) -> String {
    let mut buf: Vec<u8> = Vec::new();
    while buf.len() < cap {
        match resp.chunk().await {
            Ok(Some(chunk)) => buf.extend_from_slice(&chunk),
            Ok(None) => break,
            Err(e) => {
                tracing::warn!(
                    guardrail_name = %row,
                    http_status = resp.status().as_u16(),
                    error = call_error::error_chain(&e).as_str(),
                    error_kind = %call_error::error_kind(&e),
                    bytes_read = buf.len(),
                    "guardrail response body read failed",
                );
                break;
            }
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// The text a guardrail should scan for one message.
///
/// Scans every text surface the provider bridges can forward upstream, so
/// a caller can't hide a payload in one field while a benign value sits in
/// another. These are independent wire fields and the bridges forward
/// whichever is present:
///   * flat `content`;
///   * the `text`-type entries of `content_blocks` (empty `content` with
///     the text only in blocks is the round-trip shape, #465; a benign
///     `content` plus a payload in blocks is the split-field bypass);
///   * `extra["tool_calls"]` — history-replay tool calls travel upstream
///     verbatim through `extra` (the OpenAI bridge flattens them, the
///     Anthropic bridge translates them into `tool_use` blocks). The whole
///     payload is serialized so neither a function name nor an argument
///     can hide a banned token, matching `ChatResponse::guardrail_output_text`
///     and `redact_chat_format`, which already cover this surface.
///   * `extra["reasoning_content"]` — an assistant turn's reasoning
///     replayed in history. It is the canonical slot every vendor
///     spelling is normalised onto, and it travels upstream verbatim
///     through `extra` like `tool_calls` do, so a payload parked there
///     reaches the model unread otherwise. Reasoning the model GENERATES
///     is a different question and stays out of the output scope — this
///     helper only ever sees REQUEST messages (`check_input`); the output
///     collectors read `ChatResponse::guardrail_output_text`.
///   * reasoning content parts (`aibp_gateway::chat::reasoning_part_slots`)
///     — the same replayed reasoning written into `content` instead of the
///     slot, read IN ADDITION to the slot so a benign one cannot hide the
///     other.
///
/// Non-text content blocks (image/audio) are out of scope — multimodal
/// moderation is a separate feature. Every blob-check guardrail's input
/// collector goes through this so the families can't drift, and
/// `redact_chat_format` masks exactly this list — the two must stay in
/// lockstep or a Mask rule reports a hit on text it then forwards
/// unmasked. The local kinds (`keyword`, `pii`) read that walker instead of
/// this blob wherever a call site walks the body (#1027).
pub(crate) fn message_scan_text(m: &ChatMessage) -> String {
    let mut parts: Vec<String> = Vec::new();
    let content = m.content_str();
    if !content.is_empty() {
        parts.push(content.to_string());
    }
    if let Some(blocks) = m.content_blocks.as_ref() {
        parts.extend(
            blocks
                .iter()
                .filter(|b| b.get("type").and_then(serde_json::Value::as_str) == Some("text"))
                .filter_map(|b| b.get("text").and_then(serde_json::Value::as_str))
                .map(str::to_string),
        );
    }
    if let Some(tool_calls) = m.extra.get("tool_calls") {
        if !tool_calls.is_null() {
            parts.push(aibp_gateway::tool_calls::tool_calls_scan_text(tool_calls));
        }
    }
    if let Some(reasoning) = m.extra.get("reasoning_content").and_then(|v| v.as_str()) {
        if !reasoning.is_empty() {
            parts.push(reasoning.to_string());
        }
    }
    parts.extend(
        m.content_blocks
            .iter()
            .flatten()
            .flat_map(aibp_gateway::chat::reasoning_part_slots)
            .filter(|slot| !slot.text.is_empty())
            .map(|slot| slot.text.to_string()),
    );
    parts.join("\n")
}

/// The messages a `input_messages: latest_turn` guardrail may read: every
/// message after the last assistant one, with system and developer
/// messages dropped.
///
/// IDE and agent clients replay the whole conversation on every call, so a
/// rule that matched one message keeps matching for the rest of the
/// session. The window is the part the model has not answered yet — this
/// turn's user message together with the tool results answering it
/// (`Role::Tool` on the OpenAI wire, an Anthropic `tool_result` block, a
/// Responses `function_call_output` item). A request with no assistant
/// message narrows to every non-system message.
///
/// A TRAILING assistant message does not close the window. It is a
/// prefill — text the caller wrote for the model to continue, not a turn
/// the model has answered — so it belongs to the current turn and is
/// scanned with it. Treating it as a boundary would empty the window and
/// hand every caller a one-line bypass: append a dummy assistant message
/// and a `latest_turn` rule goes quiet. Anthropic's documented
/// assistant-prefill feature reaches the same shape by accident.
///
/// "Trailing" is measured against the last NON-SYSTEM message, not the
/// last message. System messages are outside the window wherever they
/// sit, so an assistant message followed only by system ones has still
/// answered nothing — and reading it as a boundary would leave a window
/// holding system messages alone, which is to say an empty one. Appending
/// a system message after the prefill would otherwise reopen the same
/// bypass.
///
/// This is the CHECK pass's half of the rule. The masking walkers in
/// `aibp-proxy::redact` apply the same rule to each wire shape directly,
/// because their slots are raw JSON with no `ChatFormat` to index against;
/// the e2e cases pin both halves per protocol.
pub fn latest_turn_view(req: &ChatFormat) -> ChatFormat {
    let answered = req
        .messages
        .iter()
        .rposition(|m| !m.role.is_instruction())
        .unwrap_or(0);
    let start = req.messages[..answered]
        .iter()
        .rposition(|m| m.role == Role::Assistant)
        .map_or(0, |i| i + 1);
    let mut view = req.clone();
    view.messages = req.messages[start..]
        .iter()
        .filter(|m| !m.role.is_instruction())
        .cloned()
        .collect();
    view
}

/// The guardrail `kind` discriminators compiled into this binary whose
/// availability is decided at COMPILE time.
///
/// This is the DP's capability advertisement: the heartbeat forwards it as
/// `supported_guardrail_kinds`, cp-api unions it across the connected data
/// planes, and the dashboard disables any kind absent from that union. So a
/// kind missing here is not a cosmetic gap — the kind becomes unreachable in
/// the UI and an operator asking "can this DP run that rule" is answered
/// "no" for something the DP runs perfectly well.
///
/// The list therefore covers the WHOLE `GuardrailKind` vocabulary, minus only
/// the kinds whose cargo feature is off in this build (see `build.rs`'s
/// `BuildError::FeatureDisabled` arms): a DP built without one silently
/// rejects rows of that kind, so advertising it would be the mirror-image
/// lie (#519 B.6). `keyword`, `pii`, `semantic` and `custom` have no feature
/// gate and are always present.
///
/// Strings MUST stay equal to the serde `kind` tags in
/// `aibp_core::models::GuardrailKind` (`GuardrailKind::kind_str`);
/// `supported_kinds_advertises_every_schema_kind_this_build_can_run` pins
/// both halves against the schema `schemars` derives from that enum, so a
/// newly added kind fails the test until it is either advertised here or
/// declared feature-gated.
pub fn supported_kinds() -> &'static [&'static str] {
    &[
        "keyword",
        "pii",
        #[cfg(feature = "azure-content-safety")]
        "azure_content_safety",
        #[cfg(feature = "azure-content-safety")]
        "azure_content_safety_text_moderation",
        #[cfg(feature = "aliyun-text-moderation")]
        "aliyun_text_moderation",
        #[cfg(feature = "aliyun-text-moderation")]
        "aliyun_ai_guardrail",
        #[cfg(feature = "bedrock")]
        "bedrock",
        #[cfg(feature = "lakera")]
        "lakera",
        #[cfg(feature = "openai-moderation")]
        "openai_moderation",
        #[cfg(feature = "presidio")]
        "presidio",
        // No cargo feature and no on-disk asset: the embedding call goes
        // out over the provider bridges every build already has.
        "semantic",
        // No cargo feature either: the script engine is an unconditional
        // dependency, so every build can run a custom guardrail.
        "custom",
    ]
}

/// Why a guardrail embedding dispatch produced no vector.
///
/// A closed vocabulary on purpose: the tag rides a `Bypass` reason and
/// the `unavailable` field of a `Block`, both of which reach metric
/// labels and the error envelope, so it must never carry free text or
/// screened content (#153).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedFailure {
    /// The alias names no `embedding`-kind Model in this environment, or
    /// the model has no usable provider credential.
    Unresolved,
    /// The embedding call did not answer inside the configured deadline.
    Timeout,
    /// The embedding call reached the provider and failed there, or
    /// answered with an unusable vector.
    Upstream,
}

/// A failed guardrail embedding call: the bounded [`EmbedFailure`] plus,
/// when the dispatch produced one, the underlying error for the operator
/// log. `error` goes to the log line only — never to a verdict, a tag or a
/// metric label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedError {
    pub failure: EmbedFailure,
    /// What went wrong, for the log line. It must never carry text derived
    /// from an upstream response, which can quote the screened input: an
    /// embedder keeps only a status or a decode position for those, and
    /// the [`error_chain`] for everything else. `None`
    /// when the failure is ours, not the provider's (an unresolved alias,
    /// a vector count that does not match).
    pub error: Option<String>,
    /// The embedding model as the gateway's other logs name a model: its
    /// current display name when the reference resolved, else the id or
    /// alias as configured. For the log line only. `None` when the
    /// embedder never got as far as resolving it.
    pub model: Option<String>,
}

impl From<EmbedFailure> for EmbedError {
    fn from(failure: EmbedFailure) -> Self {
        Self {
            failure,
            error: None,
            model: None,
        }
    }
}

