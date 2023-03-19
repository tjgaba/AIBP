//! What a streamed output guardrail's `max_buffer_bytes` measures (#513).
//!
//! While a stream is held back for output inspection (a hold-back
//! [`aibp_guardrails::StreamOutputPolicy`]), the cap bounds
//! the model-generated content held: assistant text, refusals, reasoning,
//! and tool-call arguments. SSE and JSON framing — event names, ids, indexes,
//! the envelope around each delta — is never counted, so the same response
//! trips the cap at the same point whichever route and wire protocol
//! carries it.
//!
//! Every hold-back route measures through this module so the definition
//! cannot drift between them. A payload that is not one JSON document
//! counts whole: nothing can separate its content from its envelope.
//!
//! Content is not memory, though: the held buffer keeps every frame whole,
//! and frames that carry no content (pings, snapshots, base64 media) count
//! nothing. So each hold-back also bounds the raw bytes it keeps, at
//! [`RAW_HOLD_FACTOR`] times the same cap, through [`HeldBuffer`]. Crossing
//! either bound is the same buffer-exceeded event.

use std::{
    collections::HashMap,
    sync::atomic::{AtomicUsize, Ordering},
};

use aibp_gateway::ChatDelta;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Raw bytes a hold-back may keep, as a multiple of `max_buffer_bytes`
/// (32 MiB at the 256 KiB default). Above the framing an ordinary token
/// stream wraps around its content — OpenAI streams of CJK text measure
/// about 75× their content, on Chat Completions and Responses alike — so a
/// normal response still trips on content first.
pub(crate) const RAW_HOLD_FACTOR: usize = 128;

/// What one hold-back buffer holds: generated content (the cap
/// `max_buffer_bytes` names) and the raw bytes kept to hold it.
#[derive(Debug, Default)]
pub(crate) struct HeldBuffer {
    content: usize,
    raw: usize,
}

impl HeldBuffer {
    pub(crate) fn hold(&mut self, content: usize, raw: usize) {
        self.content = self.content.saturating_add(content);
        self.raw = self.raw.saturating_add(raw);
    }

    /// Whether admitting one more held frame would cross either bound.
    ///
    /// The relay uses this before decoding an unterminated terminal frame so
    /// the configured raw-buffer cap wins over its otherwise fail-closed
    /// malformed-frame handling.
    pub(crate) fn would_exceed_after(
        &self,
        content: usize,
        raw: usize,
        max_buffer_bytes: usize,
    ) -> bool {
        self.content.saturating_add(content) > max_buffer_bytes
            || self.raw.saturating_add(raw) > max_buffer_bytes.saturating_mul(RAW_HOLD_FACTOR)
    }

    /// Past either bound: the content cap, or the raw-byte guard derived
    /// from it.
    pub(crate) fn exceeds(&self, max_buffer_bytes: usize) -> bool {
        self.content > max_buffer_bytes
            || self.raw > max_buffer_bytes.saturating_mul(RAW_HOLD_FACTOR)
    }
}

/// Raw bytes held back right now, across every stream in the process.
static HOLDBACK_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Bytes currently held back by streamed output guardrails, process-wide.
pub fn holdback_bytes() -> usize {
    HOLDBACK_BYTES.load(Ordering::Relaxed)
}

/// One hold-back buffer's share of [`holdback_bytes`].
///
/// Owned next to the buffer it describes and dropped with it, so a stream
/// that ends without releasing — a client that went away, a block, an
/// error — gives its share back without a release path having to.
#[derive(Debug, Default)]
pub(crate) struct HeldBytes(usize);

impl HeldBytes {
    pub(crate) fn add(&mut self, n: usize) {
        self.0 += n;
        HOLDBACK_BYTES.fetch_add(n, Ordering::Relaxed);
    }

    /// The buffer now holds exactly `n` bytes — after a partial release,
    /// or a rewrite in place that changed its length.
    pub(crate) fn set(&mut self, n: usize) {
        if n >= self.0 {
            HOLDBACK_BYTES.fetch_add(n - self.0, Ordering::Relaxed);
        } else {
            HOLDBACK_BYTES.fetch_sub(self.0 - n, Ordering::Relaxed);
        }
        self.0 = n;
    }

    pub(crate) fn clear(&mut self) {
        self.set(0);
    }
}

impl Drop for HeldBytes {
    fn drop(&mut self) {
        self.clear();
    }
}

/// The leading JSON values that fit in `cap` serialized bytes. Once one
/// does not fit, nothing after it is kept, so the values stay a prefix of
/// the stream.
#[derive(Debug, Default)]
pub(crate) struct BoundedValues {
    values: Vec<Value>,
    bytes: usize,
    full: bool,
}

impl BoundedValues {
    pub(crate) fn push(&mut self, v: &Value, cap: usize) {
        if self.full {
            return;
        }
        let len = json_len(v);
        if self.bytes.saturating_add(len) > cap {
            self.full = true;
            return;
        }
        self.bytes += len;
        self.values.push(v.clone());
    }

    /// Whether a value was refused for lack of room.
    pub(crate) fn is_full(&self) -> bool {
        self.full
    }

    /// The kept values, or `None` when there are none.
    pub(crate) fn take(&mut self) -> Option<Vec<Value>> {
        self.bytes = 0;
        (!self.values.is_empty()).then(|| std::mem::take(&mut self.values))
    }
}

fn json_len(v: &impl serde::Serialize) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut c = Count(0);
    let _ = serde_json::to_writer(&mut c, v);
    c.0
}

/// Raw size of a held chat chunk: its serialized length, which is what the
/// chunk occupies once rendered at release.
pub(crate) fn chat_chunk_raw(chunk: &aibp_gateway::ChatChunk) -> usize {
    json_len(chunk)
}

/// Held content in one normalised chat delta.
pub(crate) fn chat_delta(delta: &ChatDelta) -> usize {
    let text = delta.content.as_deref().map_or(0, str::len);
    let reasoning = delta.reasoning_content.as_deref().map_or(0, str::len);
    let tool_args: usize = delta
        .tool_calls
        .iter()
        .flatten()
        .map(|tc| {
            let function = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str);
            let custom = tc
                .get("custom")
                .and_then(|c| c.get("input"))
                .and_then(Value::as_str);
            function.map_or(0, str::len) + custom.map_or(0, str::len)
        })
        .sum();
    text + reasoning + tool_args
}

/// One stream event split the way the output guardrails read it: `scan`
/// is the generated text they inspect (assistant text, refusals, and
/// tool-call arguments), `reasoning` the generated reasoning they do not
/// inspect.
/// Both count toward the hold-back cap, so [`Parts::held`] is the cap's
/// measure and `scan` the scanner's input — one extraction for both.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Parts {
    pub(crate) scan: String,
    pub(crate) reasoning: usize,
}

impl Parts {
    pub(crate) fn held(&self) -> usize {
        self.scan.len() + self.reasoning
    }

    fn scan_str(&mut self, v: Option<&Value>) {
        if let Some(s) = v.and_then(Value::as_str) {
            self.scan.push_str(s);
        }
    }

    fn reasoning_str(&mut self, v: Option<&Value>) {
        self.reasoning += v.and_then(Value::as_str).map_or(0, str::len);
    }
}

#[derive(Clone, Copy)]
enum ResponsesCarrierMode {
    Delta,
    Snapshot,
}

const MAX_RESPONSES_HELD_CARRIERS: usize = 1_024;
const MAX_RESPONSES_HELD_ID_BYTES: usize = 512;

struct ResponsesHeldCarrier {
    bytes: usize,
    hash: Sha256,
}

/// Logical generated content currently retained by a Responses SSE
/// hold-back buffer. OpenAI emits the same text as deltas, direct `.done`
/// events, content-part/item snapshots, and the terminal response object.
/// The raw-byte cap still counts every frame, while this state prevents those
/// equivalent source carriers from consuming the content cap repeatedly.
#[derive(Default)]
pub(crate) struct ResponsesHeldContent {
    carriers: HashMap<String, ResponsesHeldCarrier>,
    saturated: bool,
}

impl ResponsesHeldContent {
    /// Returns `None` when this is not one parseable Responses SSE frame; the
    /// caller then uses the conservative generic held-content extraction.
    pub(crate) fn observe_sse_frame(&mut self, frame: &[u8]) -> Option<usize> {
        if self.saturated {
            return None;
        }
        let payload = crate::redact::frame_payload(frame)?;
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            return Some(0);
        }
        let event = serde_json::from_str::<Value>(payload).ok()?;
        self.observe_event(&event)
    }

    /// Records one parsed event. `None` asks the caller to use the generic
    /// content counter: either the ledger has reached its fixed key budget,
    /// or this event was the one that reached it.
    pub(crate) fn observe_event(&mut self, event: &Value) -> Option<usize> {
        if self.saturated {
            return None;
        }
        let held = self.observe_event_inner(event);
        (!self.saturated).then_some(held)
    }

    fn observe_event_inner(&mut self, event: &Value) -> usize {
        match event.get("type").and_then(Value::as_str) {
            Some("response.output_text.delta") => self.observe_event_content(
                event,
                "text",
                event.get("delta").and_then(Value::as_str),
                ResponsesCarrierMode::Delta,
            ),
            Some("response.refusal.delta") => self.observe_event_content(
                event,
                "refusal",
                event.get("delta").and_then(Value::as_str),
                ResponsesCarrierMode::Delta,
            ),
            Some("response.output_text.done") => self.observe_event_content(
                event,
                "text",
                event.get("text").and_then(Value::as_str),
                ResponsesCarrierMode::Snapshot,
            ),
            Some("response.refusal.done") => self.observe_event_content(
                event,
                "refusal",
                event.get("refusal").and_then(Value::as_str),
                ResponsesCarrierMode::Snapshot,
            ),
            Some("response.function_call_arguments.delta") => self.observe_event_tool(
                event,
                "function_call",
                "arguments",
                event.get("delta").and_then(Value::as_str),
                ResponsesCarrierMode::Delta,
            ),
            Some("response.mcp_call_arguments.delta") => self.observe_event_tool(
                event,
                "mcp_call",
                "arguments",
                event.get("delta").and_then(Value::as_str),
                ResponsesCarrierMode::Delta,
            ),
            Some("response.custom_tool_call_input.delta") => self.observe_event_tool(
                event,
                "custom_tool_call",
                "input",
                event.get("delta").and_then(Value::as_str),
