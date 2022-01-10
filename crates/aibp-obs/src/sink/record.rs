//! The canonical event a sink delivers, plus the batch wrapper.
//!
//! A [`SinkRecord`] wraps the existing per-request [`UsageEvent`] (the
//! canonical metadata, already mirrored to cp-api) and adds optional,
//! opt-in [`SinkContent`]. Reusing `UsageEvent` keeps the metadata schema
//! single-sourced; content lives in a separate field so the default
//! metadata-only path can never carry a prompt.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;

use super::truncate::truncate_content;
use crate::usage::UsageEvent;

/// Current canonical event schema version, emitted on every [`SinkRecord`]
/// so downstream consumers can evolve safely.
pub const SCHEMA_VERSION: &str = "1.0";

/// Captured request/response content.
///
/// Populated ONLY when an exporter opts into full-content capture
/// (`content_mode = full`); absent by default so the metadata path cannot
/// leak prompts. Size caps / truncation are applied before this is built.
#[derive(Debug, Clone, Serialize)]
pub struct SinkContent {
    /// The request prompt — serialized chat messages (JSON) or raw text.
    pub prompt: String,
    /// The assembled response text (full, post-stream).
    pub response: String,
    /// True when either field was truncated to a configured size cap.
    pub truncated: bool,
    /// Which of the two was cut, for an encoder that reports each side on
    /// its own terms. `truncated` is their OR.
    #[serde(skip)]
    pub prompt_truncated: bool,
    #[serde(skip)]
    pub response_truncated: bool,
    /// The exporter's per-field cap the content was captured under. An
    /// encoder that re-shapes the content holds the result to the same
    /// bound. `None` when no cap is known.
    #[serde(skip)]
    pub max_bytes: Option<usize>,
    /// The response as structured parts, for the encoders that report them
    /// through [`SinkContent::encode`]. `None` when it was not captured that
    /// way.
    #[serde(skip)]
    pub output: Option<crate::output::OutputCapture>,
}

impl SinkContent {
    /// Build captured content, truncating `prompt` and `response` to at most
    /// `max_bytes` each. Oversized valid JSON is reduced structurally so it
    /// stays valid JSON; other text is cut on a UTF-8 char boundary (see
    /// [`super::truncate::truncate_content`]). `truncated` is set when
    /// either field was cut.
    pub fn capture(prompt: &str, response: &str, max_bytes: usize) -> Self {
        let (prompt, p_cut) = truncate_content(prompt, max_bytes);
        let (response, r_cut) = truncate_content(response, max_bytes);
        Self {
            prompt: prompt.into_owned(),
            response: response.into_owned(),
            truncated: p_cut || r_cut,
            prompt_truncated: p_cut,
            response_truncated: r_cut,
            max_bytes: Some(max_bytes),
            output: None,
        }
    }
}

/// How one record's captured content is reported — the decision every
/// content-carrying encoder (OTLP, Datadog, SLS) shares, so the three agree
/// on which side is structured and which falls back to flat text.
///
/// A message-shaped side whose capture is complete becomes the GenAI
/// conventions' structured content, each value held to the exporter's
/// per-field cap; the two sides are judged independently. Everything else —
/// a non-message payload, content the cap cut, content that does not
/// convert — is left in `raw_prompt` / `raw_response`. An MCP call's whole
/// arguments and successful result are named on their own.
#[derive(Debug, Default)]
pub(crate) struct ContentEncoding<'a> {
    /// Only the sides that were accepted are set.
    pub structured: crate::genai::StructuredContent,
    pub tool_call_arguments: Option<&'a str>,
    pub tool_call_result: Option<&'a str>,
    pub raw_prompt: Option<&'a str>,
    pub raw_response: Option<&'a str>,
}

impl ContentEncoding<'_> {
    /// The flat prompt text for a sink without the MCP-specific fields:
    /// whatever was not structured, written even when empty, as these
    /// sinks always have.
    pub fn flat_prompt(&self) -> Option<&str> {
        self.raw_prompt.or(self.tool_call_arguments).or(self
            .structured
            .input_messages
            .is_none()
            .then_some(""))
    }

    /// The flat response counterpart of [`Self::flat_prompt`].
    pub fn flat_response(&self) -> Option<&str> {
        self.raw_response.or(self.tool_call_result).or(self
            .structured
            .output_messages
            .is_none()
            .then_some(""))
    }
}

pub(crate) fn is_mcp(event: &UsageEvent) -> bool {
    event.operation == "mcp" || event.inbound_protocol == "mcp"
}

impl SinkContent {
    pub(crate) fn encode(&self, event: &UsageEvent) -> ContentEncoding<'_> {
        let fits = |value: &str| self.max_bytes.is_none_or(|cap| value.len() <= cap);
        // Each side is judged on its own: a long answer cut by the cap does
        // not make a complete prompt any less complete.
        let prompt_whole = !self.prompt.is_empty() && !self.prompt_truncated;
        let response_whole = !self.response.is_empty() && !self.response_truncated;
        // The structured parts stand on their own completeness, not the flat
        // text's: they hold reasoning and tool calls the text never carried.
        let output = self.output.as_ref().filter(|o| !o.truncated);
        let mut enc = ContentEncoding {
            raw_prompt: (!self.prompt.is_empty()).then_some(self.prompt.as_str()),
            raw_response: (!self.response.is_empty()).then_some(self.response.as_str()),
            ..Default::default()
        };
        if is_mcp(event) {
            // Arguments and result are captured as JSON already; the result
            // is reported only for a call that succeeded.
            if prompt_whole {
                enc.tool_call_arguments = enc.raw_prompt.take();
            }
            if response_whole && (200..300).contains(&event.status_code) {
                enc.tool_call_result = enc.raw_response.take();
            }
        } else if let Some(wire) = crate::genai::PromptWire::for_operation(&event.operation) {
            let structured = crate::genai::structured_content(
                wire,
                if prompt_whole { &self.prompt } else { "" },
                if response_whole { &self.response } else { "" },
                output,
                &event.finish_reason,
