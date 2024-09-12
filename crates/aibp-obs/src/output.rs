//! The assistant output a caller received, captured in order and by kind —
//! text, reasoning, tool calls — for exporters that report the conventions'
//! structured `gen_ai.output.messages`.
//!
//! It is read off the CLIENT-FACING wire (the response body, or the SSE
//! frames as they were handed to the caller), never off an upstream: that
//! is what makes it post-masking by construction, and the same whether the
//! request was served natively or bridged from another protocol.
//!
//! What it keeps, per wire:
//!
//! - OpenAI Chat: `reasoning_content` (or `reasoning`), `content`, and
//!   `tool_calls`.
//! - Anthropic Messages: `text`, `thinking` and `tool_use` blocks.
//!   `redacted_thinking` carries no readable text and is left out.
//! - OpenAI Responses: `message` text, the readable summary and text of a
//!   `reasoning` item (never its `encrypted_content`), and `function_call`.
//!
//! Every other output kind — a refusal, audio, a server-side tool call or
//! its result — has no exact counterpart among the conventions' part
//! types and is left out rather than reported as a near-match.

use std::collections::BTreeMap;

use serde_json::{json, Value};

/// The client-facing protocol an output was written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputWire {
    OpenAiChat,
    AnthropicMessages,
    OpenAiResponses,
}

#[derive(Debug, Clone, PartialEq)]
enum Part {
    Text(String),
    Reasoning(String),
    ToolCall {
        id: Option<String>,
        name: String,
        arguments: String,
    },
}

impl Part {
    fn len(&self) -> usize {
        match self {
            Part::Text(s) | Part::Reasoning(s) => s.len(),
            Part::ToolCall {
                id,
                name,
                arguments,
            } => id.as_deref().map_or(0, str::len) + name.len() + arguments.len(),
        }
    }

    fn to_json(&self) -> Option<Value> {
        Some(match self {
            Part::Text(s) if !s.is_empty() => json!({"type": "text", "content": s}),
            Part::Reasoning(s) if !s.is_empty() => json!({"type": "reasoning", "content": s}),
            Part::ToolCall {
                id,
                name,
                arguments,
            } if !name.is_empty() => {
                let arguments = serde_json::from_str::<Value>(arguments)
                    .unwrap_or_else(|_| Value::String(arguments.clone()));
                let mut part = json!({"type": "tool_call", "name": name, "arguments": arguments});
                if let Some(id) = id.as_deref().filter(|id| !id.is_empty()) {
                    part["id"] = Value::String(id.to_string());
                }
                part
            }
            _ => return None,
        })
    }
}

/// A captured output: its parts in the order the caller received them,
/// and whether the capture cap cut it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputCapture {
    parts: Vec<Part>,
    /// The output outgrew the capture cap, so the parts are incomplete.
    pub truncated: bool,
}

impl OutputCapture {
    /// The conventions' message parts, `None` when nothing was captured.
    pub fn parts_json(&self) -> Option<Vec<Value>> {
        let parts: Vec<Value> = self.parts.iter().filter_map(Part::to_json).collect();
        (!parts.is_empty()).then_some(parts)
    }
}

/// Where an output part is being assembled. Keys order the parts: the
/// position the protocol gives the part, then the order it first appeared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SlotKey {
    position: u64,
    sub: u64,
}

/// Assembles an [`OutputCapture`] from a response body or from the SSE
/// frames of a stream, bounded to `cap` bytes of captured text.
#[derive(Debug)]
pub struct OutputCollector {
    wire: OutputWire,
    cap: usize,
    slots: BTreeMap<SlotKey, Part>,
    /// Chat assigns slots in arrival order: a tool call keeps its own by
    /// index, and text or reasoning opens a new one whenever the kind
    /// changes, so interleaved reasoning stays where it was received.
    next_sub: u64,
    chat_tools: BTreeMap<u64, u64>,
    chat_run: Option<(&'static str, u64)>,
    /// Anthropic `tool_use` slots holding the `{}` a block opened with,
    /// which the first `input_json_delta` replaces rather than extends.
    placeholder_args: std::collections::BTreeSet<SlotKey>,
    truncated: bool,
    decoder: aibp_gateway::SseDecoder,
}

impl OutputCollector {
    pub fn new(wire: OutputWire, cap: usize) -> Self {
        Self {
            wire,
            cap,
            slots: BTreeMap::new(),
            next_sub: 0,
            chat_tools: BTreeMap::new(),
            chat_run: None,
            placeholder_args: Default::default(),
            truncated: false,
            decoder: aibp_gateway::SseDecoder::new(),
        }
    }

    /// One complete response body as the caller received it.
    pub fn from_body(wire: OutputWire, cap: usize, body: &Value) -> OutputCapture {
        let mut c = Self::new(wire, cap);
        c.observe_body(body);
        c.finish()
    }

    /// Bytes of an SSE response, as handed to the caller.
    pub fn feed_sse(&mut self, bytes: &[u8]) {
        let Ok(events) = self.decoder.feed(bytes) else {
            // A frame outgrew the decoder: what follows is lost, so the
            // capture is incomplete.
            self.truncated = true;
            return;
        };
        for event in events {
            if let aibp_gateway::SseEvent::Data(payload) = event {
                if let Ok(value) = serde_json::from_str::<Value>(&payload) {
                    self.observe_event(&value);
                }
            }
        }
    }

    pub fn finish(mut self) -> OutputCapture {
        if let Ok(Some(aibp_gateway::SseEvent::Data(payload))) = self.decoder.finish() {
            if let Ok(value) = serde_json::from_str::<Value>(&payload) {
                self.observe_event(&value);
            }
        }
        OutputCapture {
            parts: self.slots.into_values().collect(),
            truncated: self.truncated,
        }
    }

    fn captured_bytes(&self) -> usize {
        self.slots.values().map(Part::len).sum()
    }

    /// Room left under the cap for `len` more bytes; past it the capture
    /// is marked cut and stops growing.
    fn admit(&mut self, len: usize) -> bool {
        if self.truncated {
            return false;
        }
        if self.captured_bytes() + len > self.cap {
            self.truncated = true;
            return false;
        }
        true
    }

    fn append(&mut self, key: SlotKey, fresh: impl FnOnce() -> Part, text: &str) {
        if text.is_empty() || !self.admit(text.len()) {
