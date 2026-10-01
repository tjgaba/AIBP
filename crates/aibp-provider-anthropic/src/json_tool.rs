//! Structured output for a Claude family without `output_config.format`,
//! on a platform's own Messages route.
//!
//! A `/v1/messages` caller asking Claude below 4.5 on Bedrock or Vertex AI
//! for structured output stays on the native Messages body: the schema
//! becomes the synthetic [`JSON_TOOL_NAME`] tool ([`inject`]), and the
//! answer's call to it is written back as the JSON text the caller asked
//! for ([`unwrap`]). Everything else the caller sent reaches the model as
//! written. The tool route answers once the call is complete, so a
//! streaming caller gets that answer as an SSE stream ([`into_sse_frames`]).

use aibp_gateway::structured_output::{
    apply_schema_limits, seal_object_schemas, ANTHROPIC_SCHEMA_LIMITS, JSON_TOOL_DESCRIPTION,
    JSON_TOOL_NAME,
};
use serde_json::{json, Value};

/// Move the body's structured-output request — the legacy top-level
/// `output_format`, which wins, or `output_config.format` — onto the
/// synthetic tool, and force it unless the caller set a `tool_choice` of
/// their own or turned thinking on (Anthropic rejects a forced choice
/// beside thinking). Returns whether the tool was injected; a format that
/// carries no JSON schema is left where it is.
pub fn inject(body: &mut Value) -> bool {
    let Some(obj) = body.as_object_mut() else {
        return false;
    };
    let legacy = obj.get("output_format").filter(|v| !v.is_null()).cloned();
    let format = legacy.clone().or_else(|| {
        obj.get("output_config")
            .and_then(|c| c.get("format"))
            .filter(|v| !v.is_null())
            .cloned()
    });
    let Some(mut schema) = format
        .filter(|f| f.get("type").and_then(Value::as_str) == Some("json_schema"))
        .and_then(|f| f.get("schema").cloned())
        .filter(Value::is_object)
    else {
        return false;
    };
    seal_object_schemas(&mut schema);
    apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);

    obj.remove("output_format");
    if let Some(Value::Object(config)) = obj.get_mut("output_config") {
        config.remove("format");
        if config.is_empty() {
            obj.remove("output_config");
        }
    }
    let tool = json!({
        "name": JSON_TOOL_NAME,
        "description": JSON_TOOL_DESCRIPTION,
        "input_schema": schema,
    });
    match obj.get_mut("tools") {
        Some(Value::Array(tools)) => tools.push(tool),
        _ => {
            obj.insert("tools".into(), Value::Array(vec![tool]));
        }
    }
    let thinking_on = obj
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|t| t != "disabled");
    let client_choice = obj.get("tool_choice").is_some_and(|c| !c.is_null());
    if !client_choice && !thinking_on {
        obj.insert(
            "tool_choice".into(),
            json!({"type": "tool", "name": JSON_TOOL_NAME}),
        );
    }
    true
}

/// Write a Messages answer's call to the synthetic tool back as text. With
/// no other tool call in the answer, the JSON is the answer: it replaces
/// the text blocks and the turn ends as `end_turn`. Beside a real tool
/// call the call is replaced in place and `tool_use` stands.
pub fn unwrap(message: &mut Value) {
    let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) else {
        return;
    };
    let is_json_tool = |b: &Value| {
        b.get("type").and_then(Value::as_str) == Some("tool_use")
            && b.get("name").and_then(Value::as_str) == Some(JSON_TOOL_NAME)
    };
    if !content.iter().any(is_json_tool) {
        return;
    }
    let real_calls_remain = content
        .iter()
        .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_use") && !is_json_tool(b));
    let as_text = |b: &Value| {
        let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
        json!({"type": "text", "text": input.to_string()})
    };
    if real_calls_remain {
        for block in content.iter_mut() {
            if is_json_tool(block) {
                *block = as_text(block);
            }
        }
        return;
    }
    let json_blocks: Vec<Value> = content
        .iter()
        .filter(|b| is_json_tool(b))
        .map(as_text)
        .collect();
    content.retain(|b| !is_json_tool(b) && b.get("type").and_then(Value::as_str) != Some("text"));
    content.extend(json_blocks);
