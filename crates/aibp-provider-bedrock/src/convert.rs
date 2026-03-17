//! JSON ↔ Smithy `Document` conversion for the Bedrock Converse tool path.
//!
//! Converse models tool input schemas
//! (`toolConfig.tools[].toolSpec.inputSchema.json`) and tool-call
//! arguments (`toolUse.input`) as [`aws_smithy_types::Document`], while
//! the gateway's OpenAI-shape surface carries the same data as
//! [`serde_json::Value`]. The Bedrock SDK ships no serde bridge between
//! the two, so these two functions are the single conversion point used
//! by the request builder ([`crate::bridge`]'s `build_tool_config`) and
//! the response / stream translators.
//!
//! Reference (Converse `ToolInputSchema.json` / `ToolUseBlock.input` are
//! `Document`): <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolInputSchema.html>

use aws_smithy_types::{Document, Number};
use serde_json::Value;

/// Convert a [`serde_json::Value`] (OpenAI tool schema / arguments) into
/// the [`Document`] the Bedrock Converse SDK builders accept.
pub(crate) fn json_to_document(value: &Value) -> Document {
    match value {
        Value::Null => Document::Null,
        Value::Bool(b) => Document::Bool(*b),
        Value::String(s) => Document::String(s.clone()),
        Value::Number(n) => {
            // Preserve the integer-vs-float distinction so a schema's
            // `3` doesn't reach the model as `3.0`. serde_json stores
            // non-negative integers as u64, negatives as i64, the rest
            // as f64; mirror that into Smithy's `Number`.
            if let Some(u) = n.as_u64() {
                Document::Number(Number::PosInt(u))
            } else if let Some(i) = n.as_i64() {
                Document::Number(Number::NegInt(i))
            } else {
                Document::Number(Number::Float(n.as_f64().unwrap_or_default()))
            }
        }
        Value::Array(items) => Document::Array(items.iter().map(json_to_document).collect()),
        Value::Object(map) => Document::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), json_to_document(v)))
                .collect(),
        ),
    }
}
