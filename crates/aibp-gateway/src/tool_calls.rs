//! Tool-call handling every bridge shares.
//!
//! Gemini's thought signature rides in the tool-call id the gateway hands a
//! client (`<id>__thought__<signature>`, the signature URL-safe base64
//! without padding), because no client protocol has another field that
//! brings it back with the history. Only the Vertex Gemini bridge reads it.
//! Every other upstream must see the base id alone: OpenAI caps tool-call
//! ids at 64 characters and Bedrock also restricts them to
//! `[A-Za-z0-9_-]`, so a conversation that started on Gemini and moves to
//! another model would otherwise be rejected.

use std::borrow::Cow;

use futures::StreamExt;
use serde_json::{json, Value};

use crate::{
    BridgeError, ChatChunk, ChatChunkStream, ChatFormat, ChatMessage, ChatResponse, FinishReason,
    Role,
};

/// Separates a tool-call id from the thought signature appended to it.
pub const THOUGHT_SIGNATURE_SEPARATOR: &str = "__thought__";

/// `id` split into its base id and the thought signature appended to it.
pub fn split_thought_signature(id: &str) -> (&str, Option<&str>) {
    match id.split_once(THOUGHT_SIGNATURE_SEPARATOR) {
        Some((base, signature)) => (base, Some(signature)),
        None => (id, None),
    }
}

/// `id` without a thought-signature suffix.
pub fn strip_thought_signature(id: &str) -> &str {
    split_thought_signature(id).0
}

fn has_signature(v: Option<&Value>) -> bool {
    v.and_then(Value::as_str)
        .is_some_and(|id| id.contains(THOUGHT_SIGNATURE_SEPARATOR))
}

fn strip_in_place(v: Option<&mut Value>) {
    if let Some(Value::String(id)) = v {
        if let Some((base, _)) = id.split_once(THOUGHT_SIGNATURE_SEPARATOR) {
            *id = base.to_string();
        }
    }
}

/// `req` with every tool-call id (assistant `tool_calls[].id`, tool
/// `tool_call_id`) reduced to its base id. Borrowed back unchanged when no
/// id carries a signature, which is every request that never touched a
/// Gemini model.
pub fn chat_without_thought_signatures(req: Cow<'_, ChatFormat>) -> Cow<'_, ChatFormat> {
    let signed = req.messages.iter().any(|m| {
        m.tool_call_id
            .as_deref()
            .is_some_and(|id| id.contains(THOUGHT_SIGNATURE_SEPARATOR))
            || m.extra
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| calls.iter().any(|c| has_signature(c.get("id"))))
    });
    if !signed {
        return req;
    }
    let mut req = req.into_owned();
    for m in &mut req.messages {
        if let Some(id) = m.tool_call_id.as_mut() {
            let base = strip_thought_signature(id).len();
            id.truncate(base);
        }
        if let Some(calls) = m.extra.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls {
                strip_in_place(call.get_mut("id"));
            }
        }
    }
    Cow::Owned(req)
}

/// Reduce every tool-call id in a raw request body (Anthropic Messages
/// `tool_use.id` / `tool_result.tool_use_id`, Responses `call_id`, chat
/// `tool_calls[].id` / `tool_call_id`) to its base id, wherever it sits.
/// A call's own arguments (`tool_use.input`, `arguments`) are the caller's
/// data and are left alone, whatever keys they hold.
pub fn strip_thought_signatures_in_body(body: &mut Value) {
    match body {
        Value::Object(obj) => {
            for (key, value) in obj.iter_mut() {
                match (key.as_str(), &*value) {
                    ("id" | "call_id" | "tool_call_id" | "tool_use_id", _) => {
                        strip_in_place(Some(value))
                    }
                    ("arguments", _) | ("input", Value::Object(_)) => {}
                    _ => strip_thought_signatures_in_body(value),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(strip_thought_signatures_in_body),
        _ => {}
    }
}

/// How a request that used the deprecated function-calling fields is
/// answered, returned by [`legacy_functions_as_tools`].
#[derive(Debug, Clone, Copy, Default)]
#[must_use = "the reply must be rendered back in the shape the caller asked for"]
pub struct LegacyFunctionCalling {
    /// The caller declared `functions` (and no `tools`), so it reads the
    /// answer's call from `message.function_call`.
    legacy_reply: bool,
}
