//! Function calling on Vertex's native Gemini wire (`:generateContent` /
//! `:streamGenerateContent`).
//!
//! The gateway carries tools in the OpenAI chat shape: `tools` /
//! `tool_choice` on the request, `tool_calls` on assistant turns and
//! `role: "tool"` results. This module translates each of those to the
//! Gemini shape and back:
//!
//! - `tools[].function` → one `{"functionDeclarations": [...]}` tool
//!   ([`gemini_tools`]); the parameters go as the typed `parameters`
//!   schema when they fit it, else verbatim as `parametersJsonSchema`
//!   ([`gemini_function_parameters`]);
//! - `tool_choice` → `toolConfig.functionCallingConfig`
//!   ([`gemini_tool_config`]);
//! - assistant `tool_calls` → `functionCall` parts, tool results →
//!   `functionResponse` parts, both carrying the call id;
//! - response `functionCall` parts → OpenAI `tool_calls`
//!   ([`tool_call_from_function_call`]).
//!
//! Thought signatures. Gemini 3 rejects history whose function calls lack
//! the `thoughtSignature` it returned with them, and an OpenAI-shaped
//! client has no field to carry one back in. The signature therefore
//! rides in the tool call id the client is handed
//! (`<id>__thought__<signature>`, URL-safe base64 without padding so the
//! id stays `[A-Za-z0-9_-]`), and is split back out here when the history
//! returns. Every other bridge strips it
//! ([`aibp_gateway::tool_calls`]). A Gemini 3 history with no signature
//! on a turn's first call (one written by another model) gets Google's
//! documented placeholder instead.
//! <https://cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures>

use aibp_gateway::{
    structured_output::{apply_schema_limits, SchemaLimits},
    tool_calls::{split_thought_signature, strip_thought_signature, THOUGHT_SIGNATURE_SEPARATOR},
    BridgeError, ChatMessage,
};
use serde_json::{json, Map, Value};

/// Base64 of `skip_thought_signature_validator`: the value Google
/// documents for function calls replayed into Gemini 3 without a
/// signature of their own (history from another model).
const PLACEHOLDER_THOUGHT_SIGNATURE: &str = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I=";

/// Longest tool call id this gateway hands out, and the character set it
/// keeps to: what OpenAI and Bedrock accept, so the base id survives a
/// conversation moving to another provider.
const MAX_TOOL_CALL_ID_LEN: usize = 64;

/// Inline internal `$ref`s and nothing else.
const INLINE_REFS_ONLY: SchemaLimits = SchemaLimits {
    noted_constraints: &[],
    dropped_keywords: &[],
    allowed_min_items: None,
    relax_one_of: false,
    inline_internal_refs: true,
};

/// The members of Gemini's `Schema` type a function's `parameters` may
/// carry. Anything else is rejected by name upstream.
const SCHEMA_FIELDS: &[&str] = &[
    "type",
    "format",
    "title",
    "description",
    "nullable",
    "default",
    "items",
    "minItems",
    "maxItems",
    "enum",
    "properties",
    "propertyOrdering",
    "required",
    "minProperties",
    "maxProperties",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "pattern",
    "example",
    "anyOf",
];

/// JSON Schema keywords the typed `Schema` has no equivalent for. A schema
/// using any of them goes as `parametersJsonSchema` rather than losing
/// the constraint.
const UNTYPED_KEYWORDS: &[&str] = &[
    "oneOf",
    "allOf",
    "not",
    "if",
    "then",
    "else",
    "const",
    "contains",
    "patternProperties",
    "prefixItems",
    "propertyNames",
    "dependentSchemas",
    "dependentRequired",
    "unevaluatedProperties",
    "unevaluatedItems",
    "$ref",
    "$dynamicRef",
];

/// Whether `model` is Gemini 3 or newer — the generations that require a
/// thought signature on every replayed function call, and so get the
/// placeholder when the history has none.
///
/// Only names recognisably older are excluded, so an alias such as
/// `gemini-flash-latest` that tracks the newest generation counts as
/// new.
pub(crate) fn gemini_3_or_newer(model: &str) -> bool {
    let name = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    if name.is_empty() || name.chars().all(|c| c.is_ascii_digit()) || name.starts_with("gemma-") {
        return false;
    }
    let Some(rest) = name.strip_prefix("gemini-") else {
        return true;
    };
    // A name segment ends at `-` or at the end of the name.
    let ends_segment = |s: &str| s.is_empty() || s.starts_with('-');
    let older_generation = |rest: &str| -> bool {
        let Some(after_major) = rest.strip_prefix(['1', '2']) else {
            return false;
        };
        if ends_segment(after_major) {
            return true;
        }
        after_major.strip_prefix('.').is_some_and(|minor| {
            let digits = minor.chars().take_while(char::is_ascii_digit).count();
            digits > 0 && ends_segment(&minor[digits..])
        })
    };
    let undated = |rest: &str| -> bool {
        if rest.strip_prefix("exp").is_some_and(ends_segment) {
            return true;
        }
        ["pro", "flash"].iter().any(|family| {
            rest.strip_prefix(family).is_some_and(|tail| {
                ends_segment(tail) && tail != "-latest" && tail != "-lite-latest"
            })
        })
    };
    !(older_generation(rest) || undated(rest))
}

/// `tools` → Gemini's `tools` array: every function tool becomes a
/// declaration in ONE `functionDeclarations` tool. An OpenAI `custom` tool
/// takes free-form text, which Gemini has no declaration for, and is
/// dropped; a tool of any other type (another provider's hosted tool) is
/// refused.
///
/// The parameters go as `parametersJsonSchema`, verbatim, on the families
/// that take it ([`takes_parameters_json_schema`]); older ones get the typed
/// `parameters` schema where it can express them
/// ([`gemini_function_parameters`]).
pub(crate) fn gemini_tools(
    tools: &Value,
    upstream_model: &str,
) -> Result<Option<Vec<Value>>, BridgeError> {
    let entries = match tools {
        Value::Null => return Ok(None),
        Value::Array(entries) => entries,
        _ => return Err(BridgeError::InvalidRequest("tools must be an array".into())),
    };
    let json_schema = takes_parameters_json_schema(upstream_model);
    let mut declarations = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let kind = entry.get("type").and_then(Value::as_str);
        // `{"type":"function","function":{...}}`, or the bare function
        // object some clients send.
        let function = match (kind, entry.get("function")) {
            (Some("custom"), _) => continue,
            (None | Some("function"), Some(f)) => f,
            (None, None) if entry.get("name").is_some() => entry,
            _ => {
                return Err(BridgeError::InvalidRequest(format!(
                    "tool type {:?} is not supported for this model; only function tools are",
                    kind.unwrap_or("<missing>")
                )))
            }
        };
        let Some(name) = function.get("name").and_then(Value::as_str) else {
            return Err(BridgeError::InvalidRequest(format!(
                "tools[{i}].function.name is required"
            )));
        };
        let mut declaration = Map::new();
        declaration.insert("name".into(), name.into());
        if let Some(description) = function.get("description").filter(|d| !d.is_null()) {
            declaration.insert("description".into(), description.clone());
        }
        match function.get("parameters") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if s.is_empty() => {
                let key = if json_schema {
                    "parametersJsonSchema"
                } else {
                    "parameters"
                };
