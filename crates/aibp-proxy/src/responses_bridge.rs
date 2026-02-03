//! Cross-provider translation for `POST /v1/responses` (#825).
//!
//! The Responses API is OpenAI-specific, but clients such as the `codex`
//! CLI point it at non-OpenAI models. For an OpenAI upstream the handler
//! forwards the body verbatim (see [`crate::responses`]); for any other
//! provider this module translates the request into the gateway's
//! canonical [`ChatFormat`], so it can be dispatched through the same
//! provider [`Bridge`](aibp_gateway::Bridge) `/v1/chat/completions` uses,
//! and re-encodes the bridge's response back into the Responses API shape
//! — non-streaming JSON and streaming SSE. This mirrors the cross-provider
//! path of `/v1/messages` (`messages::cross_provider_dispatch`).
//!
//! Only the Responses fields that map cleanly onto chat completions are
//! carried (`instructions`, `input` — including its image / file / audio
//! content parts —, `tools`, `tool_choice`, `temperature`, `top_p`,
//! `max_output_tokens`, `stream`, `reasoning.effort`, and `text.format` as
//! `response_format`). Other OpenAI-only knobs (`store`,
//! `previous_response_id`, `text.verbosity`, …) are dropped rather than
//! forwarded — the downstream provider bridges flatten unknown `extra`
//! fields onto the upstream wire, where an OpenAI-only key would 400 (e.g.
//! Anthropic).

use std::sync::Arc;
use std::time::Instant;

use aibp_gateway::{
    ChatChunk, ChatChunkStream, ChatFormat, ChatMessage, ChatResponse, FinishReason, Role,
    UsageStats,
};
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::attempt::RecordsStreamRefusal;

/// Translate a `/v1/responses` request body into the gateway's canonical
/// [`ChatFormat`]. Unlike `responses::responses_input_to_chat` (which is a
/// lossy, text-only projection used solely for input-guardrail scanning),
/// this is the faithful transform actually dispatched upstream: it carries
/// roles, tool calls, tool results, tools, and sampling params.
pub fn responses_request_to_chat(model: &str, body: &Value) -> ChatFormat {
    let mut messages: Vec<ChatMessage> = Vec::new();

    // Top-level `instructions` is the Responses-API system prompt.
    if let Some(instructions) = body.get("instructions").and_then(|v| v.as_str()) {
        if !instructions.is_empty() {
            messages.push(ChatMessage::system(instructions.to_string()));
        }
    }

    match body.get("input") {
        Some(Value::String(text)) => {
            if !text.is_empty() {
                messages.push(ChatMessage::user(text.clone()));
            }
        }
        Some(Value::Array(items)) => {
            for item in items {
                append_input_item(&mut messages, item);
            }
            messages = attach_replayed_reasoning(messages);
        }
        _ => {}
    }

    let mut chat = ChatFormat::new(model, messages);
    chat.temperature = body.get("temperature").and_then(|v| v.as_f64());
    chat.top_p = body.get("top_p").and_then(|v| v.as_f64());
    // Responses calls the cap `max_output_tokens`; tolerate `max_tokens`
    // too for clients that send the chat-style name. A value that doesn't
    // fit u32 is dropped (left unset) rather than silently wrapped to a
    // small/zero cap.
    chat.max_tokens = body
        .get("max_output_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    chat.stream = body.get("stream").and_then(|v| v.as_bool());

    // Tools/tool_choice ride `extra` in OpenAI chat shape; every provider
    // bridge translates that shape to its own (Anthropic, Gemini, …), so
    // emitting it here is all that's needed. `tool_choice` only travels
    // with a surviving `tools` list: a chat-completions upstream rejects
    // it on its own ("'tool_choice' is only allowed when 'tools' are
    // specified"), and the Responses API accepts requests that carry an
    // empty or hosted-tools-only list alongside one — a shape the Codex
    // CLI sends on every context compaction (AIBP-Cloud#1614).
    match body.get("tools").and_then(responses_tools_to_chat) {
        Some(tools) => {
            chat.extra.insert("tools".to_string(), tools);
            if let Some(tc) = body
                .get("tool_choice")
                .and_then(responses_tool_choice_to_chat)
            {
                chat.extra.insert("tool_choice".to_string(), tc);
            }
            // `parallel_tool_calls` is the same boolean in both APIs, and
            // travels under the same condition as `tool_choice`.
            if let Some(p) = body.get("parallel_tool_calls").and_then(Value::as_bool) {
                chat.extra
                    .insert("parallel_tool_calls".to_string(), Value::Bool(p));
            }
        }
        // A caller that asked for a tool call and lost it to this filter
        // gets prose back instead of an upstream 400; say so, or the
        // downgrade is invisible from the logs.
        None if body.get("tool_choice").is_some() || body.get("parallel_tool_calls").is_some() => {
            tracing::debug!(
                "dropping tool_choice/parallel_tool_calls on the chat bridge: no tool survived translation"
            )
        }
        None => {}
    }
    if let Some(effort) = body.pointer("/reasoning/effort").and_then(Value::as_str) {
        chat.extra
            .insert("reasoning_effort".to_string(), effort.into());
    }
    // Structured outputs: Responses spells them `text.format`, chat spells
    // them `response_format`. Dropping the field made a caller that asked for
    // a schema get prose back.
    if let Some(rf) = body
        .get("text")
        .and_then(responses_text_format_to_response_format)
    {
        chat.extra.insert("response_format".to_string(), rf);
    }
    chat
}

/// Append one Responses-API `input` array element as chat message(s).
fn append_input_item(messages: &mut Vec<ChatMessage>, item: &Value) {
    // A bare-string element is user text.
    if let Some(text) = item.as_str() {
        if !text.is_empty() {
            messages.push(ChatMessage::user(text.to_string()));
        }
        return;
    }

    match item.get("type").and_then(|t| t.as_str()) {
        // A prior assistant tool call replayed for the agent loop.
        Some("function_call") => {
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            // A call to a namespace sub-tool goes back under the flattened
            // name the model was offered it as (see
            // [`namespace_chat_tool_name`]).
            let name = match item
                .get("namespace")
                .and_then(Value::as_str)
                .filter(|ns| !ns.is_empty())
            {
                Some(namespace) => namespace_chat_tool_name(namespace, name),
                None => name.to_string(),
            };
            let arguments = item.get("arguments").and_then(|v| v.as_str()).unwrap_or("");
            push_tool_call(
                messages,
                json!({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }),
            );
        }
        // A prior custom-tool call replayed for the agent loop. The request
        // side gave the model a function tool taking one string
        // (`custom_tool_parameters`), so the replayed call has to go back in
        // that same shape or the history stops matching the tools the model
        // was given.
        Some("custom_tool_call") => {
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let input = item.get("input").and_then(|v| v.as_str()).unwrap_or("");
            push_tool_call(
                messages,
                json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": wrap_custom_tool_input(input),
                    },
                }),
            );
        }
        // The tool result fed back by the caller → a `tool` role message.
        // A custom tool's result item is the same shape under a different
        // type name, and its `output` takes the same string-or-parts union.
        Some("function_call_output" | "custom_tool_call_output") => {
            let call_id = item
                .get("call_id")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let output = item
                .get("output")
                .map(function_call_output_to_chat)
                .unwrap_or_else(|| ChatContent {
                    text: String::new(),
                    blocks: None,
                });
            messages.push(ChatMessage {
                role: Role::Tool,
                content: Some(output.text),
                content_blocks: output.blocks,
                name: None,
                tool_call_id: Some(call_id.to_string()),
                extra: Map::new(),
            });
        }
        // The model's own earlier chain-of-thought. It becomes an assistant
        // message carrying nothing but `reasoning_content`, which
        // [`attach_replayed_reasoning`] then folds onto the assistant turn it
        // belongs to. An item with no readable text (only
        // `encrypted_content`, which is another provider's ciphertext)
        // replays nothing.
        Some("reasoning") => {
            if let Some(text) = replayed_reasoning_text(item) {
                let mut extra = Map::new();
                extra.insert(REASONING_CONTENT.to_string(), Value::String(text));
                messages.push(ChatMessage {
                    role: Role::Assistant,
                    content: None,
                    content_blocks: None,
                    name: None,
                    tool_call_id: None,
                    extra,
                });
            }
        }
        // A `message` item (or an untyped `{role, content}` element).
        _ => {
            let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = item
                .get("content")
                .map(responses_content_to_chat)
                .unwrap_or_else(|| ChatContent {
                    text: String::new(),
                    blocks: None,
                });
            // A turn made only of images / files / audio still has to reach
            // the upstream: it carries an array `content`, not the empty
            // string that used to erase it here.
            if content.is_empty() {
                return;
            }
            messages.push(content.into_message(match role {
                "assistant" => Role::Assistant,
                "system" | "developer" => Role::System,
                _ => Role::User,
            }));
        }
    }
}

/// Append an OpenAI-shape tool call, folding it into the immediately
/// preceding assistant message: parallel `function_call` items land in one
/// `tool_calls` array, and the calls a model made right after its text go
/// back on that same turn (content + `tool_calls`) — the shape the model
/// produced them in, which the Responses history splits into a `message`
/// item followed by `function_call` items. A replayed reasoning item's own
/// assistant message takes the calls that follow it the same way.
fn push_tool_call(messages: &mut Vec<ChatMessage>, tc: Value) {
    if let Some(last) = messages.last_mut() {
        if matches!(last.role, Role::Assistant) {
            match last.extra.get_mut("tool_calls") {
                Some(Value::Array(arr)) => arr.push(tc),
                _ => {
                    last.extra
                        .insert("tool_calls".to_string(), Value::Array(vec![tc]));
                }
            }
            return;
        }
    }
    let mut extra = Map::new();
    extra.insert("tool_calls".to_string(), Value::Array(vec![tc]));
    messages.push(ChatMessage {
        role: Role::Assistant,
        content: None,
        content_blocks: None,
        name: None,
        tool_call_id: None,
        extra,
    });
}

/// The chat message field a replayed reasoning item travels in — the one
/// the OpenAI-compatible reasoning models (DeepSeek, GLM, Qwen, Kimi, …)
/// read their own earlier chain-of-thought from on an assistant turn.
const REASONING_CONTENT: &str = "reasoning_content";

/// The plaintext of a replayed `reasoning` input item: its `content` parts
/// when they carry any text, otherwise its `summary` parts; each part
/// trimmed and the non-blank ones joined by newlines. `encrypted_content`
/// is never read — it is another provider's ciphertext and means nothing to
/// the upstream this request is going to.
fn replayed_reasoning_text(item: &Value) -> Option<String> {
    let parts_text = |parts: &Value, skip_opaque: bool| -> Option<String> {
        let parts = parts.as_array()?;
        let texts: Vec<&str> = parts
            .iter()
            .filter(|p| {
                !skip_opaque
                    || !matches!(
                        p.get("type").and_then(Value::as_str),
                        Some("encrypted_content" | "redacted_thinking")
                    )
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .collect();
        (!texts.is_empty()).then(|| texts.join("\n"))
    };
    // Parts arrays only, the shape the API defines: they are also the only
    // shape the input mask rewrites, so a bare-string `content` would reach
    // the upstream past a Mask rule that reported a hit on it.
    item.get("content")
        .and_then(|c| parts_text(c, true))
        .or_else(|| item.get("summary").and_then(|s| parts_text(s, false)))
}

/// Fold each reasoning-only assistant message onto the assistant message
/// that follows it, so the chain-of-thought rides the turn that carries the
/// answer or the tool calls it led to — the placement the OpenAI-compatible
/// reasoning models expect, some of which reject a multi-turn request whose
/// assistant turns lost their reasoning. Consecutive reasoning items join,
/// in order, ahead of any reasoning the target already carries.
///
/// Reasoning that no assistant message follows (the next turn is the user's,
/// a tool result, or the end of the input) stays a message of its own so it
/// is still passed back rather than dropped.
fn attach_replayed_reasoning(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    fn flush_standalone(pending: &mut Vec<String>, out: &mut Vec<ChatMessage>) {
        for text in pending.drain(..) {
            let mut extra = Map::new();
            extra.insert(REASONING_CONTENT.to_string(), Value::String(text));
            // `""`, not `null`: a turn with no tool call and no text still
            // states an (empty) answer.
            out.push(ChatMessage {
                role: Role::Assistant,
                content: Some(String::new()),
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra,
            });
        }
    }

    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut pending: Vec<String> = Vec::new();
    for mut m in messages {
        if m.is_reasoning_only() {
            if let Some(Value::String(text)) = m.extra.remove(REASONING_CONTENT) {
                pending.push(text);
            }
            continue;
        }
        if !pending.is_empty() {
            if matches!(m.role, Role::Assistant) {
                let existing = m
                    .extra
                    .get(REASONING_CONTENT)
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                pending.extend(existing);
                m.extra.insert(
                    REASONING_CONTENT.to_string(),
                    Value::String(pending.join("\n")),
                );
                pending.clear();
            } else {
                flush_standalone(&mut pending, &mut out);
            }
        }
        out.push(m);
    }
    flush_standalone(&mut pending, &mut out);
    out
}

/// A Responses-API content slot rendered for a chat message: the
/// concatenated text of its text parts, plus the OpenAI chat content-block
/// array when the slot carried anything a chat message can only express as
/// blocks (an image, a file, audio).
///
/// `blocks` stays `None` for a text-only slot so the common case keeps the
/// bare-string wire shape it has always had; when it is `Some`, the
/// OpenAI-compatible bridge forwards the array verbatim and the bridges that
/// build their own request shape (Anthropic / Gemini / Bedrock) translate
/// it through `aibp_gateway::content_part`.
struct ChatContent {
    text: String,
    blocks: Option<Vec<Value>>,
}

impl ChatContent {
    fn into_message(self, role: Role) -> ChatMessage {
        let mut message = ChatMessage {
            role,
            content: Some(self.text),
            content_blocks: self.blocks,
            name: None,
            tool_call_id: None,
            extra: Map::new(),
        };
        // The text is the text blocks' own; hold it once.
        message.drop_derived_content();
        message
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty() && self.blocks.is_none()
    }
}

/// Translate a Responses-API content slot (a bare string, or an array of
/// typed input parts) into chat-completions content.
///
/// Part mapping, the OpenAI chat shape for each:
///   * `input_text` / `output_text` / `text` → `{type:"text", text}`
///   * `input_image` → `{type:"image_url", image_url:{url, detail?}}`, the
///     `image_url` passed through as given (an https URL or a `data:` URL)
///   * `input_file` → `{type:"file", file:{file_data?, filename?, file_id?}}`
///   * `input_audio` → `{type:"input_audio", input_audio:{data, format}}`
///
/// Parts that carry none of the above are skipped.
fn responses_content_to_chat(v: &Value) -> ChatContent {
    match v {
        Value::String(s) => ChatContent {
            text: s.clone(),
            blocks: None,
        },
        Value::Array(parts) => {
            let mut text = String::new();
            let mut blocks: Vec<Value> = Vec::new();
            let mut has_non_text = false;
            for part in parts {
                // A bare string element is text, as it is at the top level.
                if let Some(s) = part.as_str() {
                    text.push_str(s);
                    blocks.push(json!({"type": "text", "text": s}));
                    continue;
                }
                match part.get("type").and_then(Value::as_str) {
                    Some("input_image") => {
                        if let Some(block) = input_image_block(part) {
                            blocks.push(block);
                            has_non_text = true;
                        }
                    }
                    Some("input_file") => {
                        if let Some(block) = input_file_block(part) {
                            blocks.push(block);
                            has_non_text = true;
                        }
                    }
                    Some("input_audio") => {
                        if let Some(block) = input_audio_block(part) {
                            blocks.push(block);
                            has_non_text = true;
                        }
                    }
                    // `input_text` / `output_text` / `text`, and any other
                    // part that carries a `text` member.
                    _ => {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                            blocks.push(json!({"type": "text", "text": t}));
                        }
                    }
                }
            }
            ChatContent {
                text,
                // Text-only slots keep the bare-string shape.
                blocks: has_non_text.then_some(blocks),
            }
        }
        _ => ChatContent {
            text: String::new(),
            blocks: None,
        },
    }
}

/// `input_image` → the chat `image_url` part. `detail` rides along only
/// when the caller set it, so an upstream applies its own default.
///
/// An `input_image` that carries only a `file_id` (an image uploaded to
/// OpenAI's Files API) has no chat-completions equivalent — the chat part
/// addresses an image by URL or `data:` URL and nothing else — so it maps
/// to no block at all rather than to an `image_url` with an empty `url`,
/// which every chat upstream rejects.
fn input_image_block(part: &Value) -> Option<Value> {
    let url = part
        .get("image_url")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let mut image_url = Map::new();
    image_url.insert("url".to_string(), json!(url));
    if let Some(detail) = part.get("detail").and_then(Value::as_str) {
        image_url.insert("detail".to_string(), json!(detail));
    }
    Some(json!({"type": "image_url", "image_url": Value::Object(image_url)}))
}

/// `input_file` → the chat `file` part, carrying whichever of
/// `file_data` / `filename` / `file_id` the caller sent.
fn input_file_block(part: &Value) -> Option<Value> {
    let mut file = Map::new();
    for key in ["file_data", "filename", "file_id"] {
        if let Some(v) = part.get(key).filter(|v| !v.is_null()) {
            file.insert(key.to_string(), v.clone());
        }
    }
    (!file.is_empty()).then(|| json!({"type": "file", "file": Value::Object(file)}))
}

/// `input_audio` → the chat `input_audio` part (`data` + `format`).
fn input_audio_block(part: &Value) -> Option<Value> {
    // The Responses part nests the pair under `input_audio`; tolerate the
    // flattened spelling some clients send.
    let src = part.get("input_audio").unwrap_or(part);
    let mut audio = Map::new();
    for key in ["data", "format"] {
        if let Some(v) = src.get(key).filter(|v| !v.is_null()) {
            audio.insert(key.to_string(), v.clone());
        }
    }
    (!audio.is_empty()).then(|| json!({"type": "input_audio", "input_audio": Value::Object(audio)}))
}

/// A `function_call_output.output` rendered as chat `tool` content.
///
/// The chat `tool` role is text-only, so the output is always a plain
/// string: OpenAI rejects a `tool` message carrying an `image_url` part
/// outright ("Image URLs are only allowed for messages with role 'user'"),
/// and the bridges that do not speak content blocks (Anthropic, Gemini,
/// Bedrock) read the concatenated text anyway — so forwarding the image
/// would turn a tool result that used to answer into a 400 without any
/// upstream gaining the image. Non-text parts are dropped and their text
/// siblings still reach the model.
fn function_call_output_to_chat(output: &Value) -> ChatContent {
    // A tool that returned JSON reaches the upstream as that JSON
    // serialised — a chat `tool` message carries a string, and rendering
    // the value as an empty one erased the result. An array is ambiguous:
    // it is the Responses content-part shape when its elements are parts,
    // and a plain JSON array (a list of records, say) otherwise, which
    // would parse as parts and come out empty. An array that is both
    // keeps its parts as text and serialises the rest in place, so no
    // element the tool returned is silently dropped. `null` and an
    // absent output stay the empty string.
    match output {
        Value::Object(_) | Value::Number(_) | Value::Bool(_) => {
            return ChatContent {
                text: serde_json::to_string(output).unwrap_or_default(),
                blocks: None,
            }
        }
        // An array holding no content part at all is one JSON value —
        // a list of records, say — and is serialised whole.
        Value::Array(items) if !items.is_empty() && !items.iter().any(is_content_part) => {
            return ChatContent {
                text: serde_json::to_string(output).unwrap_or_default(),
                blocks: None,
            }
        }
        // A mixed array is rendered element by element: every element
        // the model would otherwise never see arrives as its own JSON,
        // in the position the tool put it in.
        Value::Array(items) => {
            let mut text = String::new();
            for item in items {
                if is_content_part(item) {
                    if let Some(s) = item.as_str() {
                        text.push_str(s);
                    } else if let Some(t) = item.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                    // A typed non-text part (an image, a file, audio) has
                    // no text and no `tool`-role counterpart; it is the
                    // one thing this role cannot carry.
                } else {
                    text.push_str(&serde_json::to_string(item).unwrap_or_default());
                }
            }
            return ChatContent { text, blocks: None };
        }
        _ => {}
    }
    let mut content = responses_content_to_chat(output);
    content.blocks = None;
    content
}

/// Whether one array element is a Responses content part rather than a
/// member of a plain JSON array: a bare string, a typed part this bridge
/// maps, or anything carrying a `text` member.
fn is_content_part(item: &Value) -> bool {
    if item.is_string() {
        return true;
    }
    if item.get("text").is_some_and(Value::is_string) {
        return true;
    }
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("input_text" | "output_text" | "text" | "input_image" | "input_file" | "input_audio")
    )
}

/// Translate the Responses `text.format` object into the chat
/// `response_format` object:
///   * `{type:"json_schema", name, schema, strict, description}` →
///     `{type:"json_schema", json_schema:{name, schema, strict, description}}`
///     (members the caller omitted stay omitted)
///   * `{type:"json_object"}` → `{type:"json_object"}`
///   * `{type:"text"}`, anything else → `None`, so the field stays off the wire
///
/// `text.verbosity` has no chat-completions counterpart on this path and
/// keeps being dropped.
fn responses_text_format_to_response_format(text: &Value) -> Option<Value> {
    let format = text.get("format")?;
    match format.get("type").and_then(Value::as_str)? {
        "json_schema" => {
            let mut schema = Map::new();
            for key in ["name", "schema", "strict", "description"] {
                if let Some(v) = format.get(key).filter(|v| !v.is_null()) {
                    schema.insert(key.to_string(), v.clone());
                }
            }
            Some(json!({"type": "json_schema", "json_schema": Value::Object(schema)}))
        }
        "json_object" => Some(json!({"type": "json_object"})),
        _ => None,
    }
}

/// Translate Responses-API `tools` into OpenAI chat tools.
///
///   * `{type:"function", name, description, parameters}` →
///     `{type:"function", function:{name, description, parameters}}`
///   * `{type:"custom", name, description, format}` → a function tool with
///     the single-string schema in [`custom_tool_parameters`]; a freeform
///     tool has no chat counterpart, and a function tool taking one string
///     is the shape that keeps the model able to call it. A grammar under
///     `format.definition` rides along in the description, the only place a
///     chat upstream will read it.
///   * `{type:"namespace", name, description, tools:[…]}` → one function
///     tool per `function` sub-tool, named `<namespace>__<tool>` (see
///     [`namespace_chat_tool_name`]) and described by the namespace's
///     description followed by the sub-tool's own. A sub-tool whose
///     flattened name is already a top-level function's is left out, so
///     the model is never offered two tools under one name.
///   * hosted tools (`web_search*`, `file_search`, `code_interpreter`,
///     `mcp`, `computer_use*`, `image_generation`, …) have no chat
///     equivalent and are dropped.
///
/// Returns `None` when nothing translates so the field stays absent from
/// the wire.
fn responses_tools_to_chat(tools: &Value) -> Option<Value> {
    let arr = tools.as_array()?;
    let top_level_functions = top_level_function_names(arr);
    let out: Vec<Value> = arr
        .iter()
        .flat_map(|t| -> Vec<Value> {
            match t.get("type").and_then(|v| v.as_str()) {
                Some("function") => function_chat_tool(t, None).into_iter().collect(),
                Some("namespace") => namespace_members(t)
                    .filter(|(chat_name, _, _)| !top_level_functions.contains(chat_name.as_str()))
                    .filter_map(|(chat_name, member, description)| {
                        function_chat_tool(member, Some((chat_name, description)))
                    })
                    .collect(),
                Some("custom") => custom_chat_tool(t).into_iter().collect(),
                _ => Vec::new(),
            }
        })
        .collect();
    (!out.is_empty()).then_some(Value::Array(out))
}

/// A Responses `function` tool as a chat function tool. `rename` carries
/// the flattened name and combined description of a namespace sub-tool.
fn function_chat_tool(t: &Value, rename: Option<(String, Option<String>)>) -> Option<Value> {
    let name = t.get("name").and_then(|v| v.as_str())?;
    let mut func = Map::new();
    match rename {
        Some((chat_name, description)) => {
            func.insert("name".to_string(), json!(chat_name));
            if let Some(d) = description {
                func.insert("description".to_string(), json!(d));
            }
        }
        None => {
            func.insert("name".to_string(), json!(name));
            if let Some(d) = t.get("description") {
                func.insert("description".to_string(), d.clone());
            }
        }
    }
    if let Some(p) = t.get("parameters") {
        func.insert("parameters".to_string(), p.clone());
    }
    Some(json!({"type": "function", "function": Value::Object(func)}))
}

/// The chat function name a namespace sub-tool travels under: chat tools
/// are one flat list, so the namespace is folded into the name. Both
/// directions of the translation derive it here — the request side names
/// the tool and re-names replayed calls with it, the reply side maps a call
/// back through [`ResponsesReplyContext`].
fn namespace_chat_tool_name(namespace: &str, tool: &str) -> String {
    format!("{namespace}__{tool}")
}

/// Names of the top-level `function` tools a request declared.
fn top_level_function_names(tools: &[Value]) -> std::collections::BTreeSet<&str> {
    tools
        .iter()
        .filter(|t| t.get("type").and_then(Value::as_str) == Some("function"))
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect()
}

/// The `function` sub-tools of one `namespace` tool, each as
/// `(flattened chat name, sub-tool, description)`. The description is the
/// namespace's followed by the sub-tool's, so the model still reads what
/// the group is for; either alone when the other is missing.
fn namespace_members(t: &Value) -> impl Iterator<Item = (String, &Value, Option<String>)> {
    let namespace = t.get("name").and_then(Value::as_str).unwrap_or_default();
    let namespace_description = t
        .get("description")
        .and_then(Value::as_str)
        .filter(|d| !d.is_empty());
    t.get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(move |_| !namespace.is_empty())
        .filter(|m| m.get("type").and_then(Value::as_str) == Some("function"))
        .filter_map(move |m| {
            let name = m.get("name").and_then(Value::as_str)?;
            let own = m
                .get("description")
                .and_then(Value::as_str)
                .filter(|d| !d.is_empty());
            let description = match (namespace_description, own) {
                (Some(ns), Some(own)) => Some(format!("{ns}\n\n{own}")),
                (Some(ns), None) => Some(ns.to_string()),
                (None, own) => own.map(str::to_string),
            };
            Some((namespace_chat_tool_name(namespace, name), m, description))
        })
}

/// A Responses `custom` tool as a chat function tool taking one string.
fn custom_chat_tool(t: &Value) -> Option<Value> {
    let name = t.get("name").and_then(|v| v.as_str())?;
    let mut description = t
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    description.push_str(&custom_tool_grammar_suffix(t.get("format")));
    let mut func = Map::new();
    func.insert("name".to_string(), json!(name));
    if !description.is_empty() {
        func.insert("description".to_string(), json!(description));
    }
    func.insert("parameters".to_string(), custom_tool_parameters(name));
    Some(json!({"type": "function", "function": Value::Object(func)}))
}

/// The single string parameter a `custom` tool takes once it has been
/// translated into a function tool. Both directions of the translation
/// read this one constant — the request side wraps the freeform input in
/// it, the reply side unwraps it back out — so the pair cannot drift.
const CUSTOM_TOOL_INPUT_PARAM: &str = "content";

/// The JSON-schema a `custom` tool takes once it is a function tool: one
/// required string holding whatever the freeform tool would have received.
fn custom_tool_parameters(name: &str) -> Value {
    json!({
        "type": "object",
        "properties": {
            CUSTOM_TOOL_INPUT_PARAM: {
                "type": "string",
                "description": format!("The {name} content following the specified format"),
            }
        },
        "required": [CUSTOM_TOOL_INPUT_PARAM],
    })
}

/// A custom tool's freeform input, wrapped as the function `arguments`
/// string the single-parameter schema above describes.
fn wrap_custom_tool_input(input: &str) -> String {
    json!({ CUSTOM_TOOL_INPUT_PARAM: input }).to_string()
}

/// The freeform `input` of a custom tool call, unwrapped from the function
/// `arguments` the model produced against that schema.
///
/// A model that did not follow the schema — `arguments` that are not JSON,
/// or JSON without the parameter as a string — has its raw argument string
/// forwarded instead. That is the text the caller's freeform tool was going
/// to receive either way, and dropping it would lose the call's whole
/// payload.
fn unwrap_custom_tool_input(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .as_ref()
        .and_then(Value::as_object)
        // Exactly the one member the wrapper has. A model that answered
        // with its freeform payload verbatim may itself have produced a
        // JSON object carrying a `content` field beside others — reading
        // that as the wrapper would deliver the inner string and silently
        // drop the rest, which is corruption rather than a fallback. An
        // object that IS exactly `{"content": "…"}` stays ambiguous and is
        // unwrapped; nothing on the wire can separate the two.
        .filter(|o| o.len() == 1)
        .and_then(|o| o.get(CUSTOM_TOOL_INPUT_PARAM))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| arguments.to_string())
}

/// What the reply translators need to know about the Responses request
/// they are answering.
///
/// The request side turns `custom` tools and namespace sub-tools into
/// ordinary chat function tools ([`responses_tools_to_chat`]), so a reply
/// arrives as a chat tool call carrying nothing that says which Responses
/// tool it came from; the caller is waiting for a `custom_tool_call` item,
/// or a `function_call` naming the sub-tool and its `namespace`, so only the
/// request's own tool list can tell them apart. Every Response object also
/// echoes the request's own settings ([`response_echo_fields`]).
#[derive(Debug, Clone)]
pub struct ResponsesReplyContext {
    custom_tools: std::collections::BTreeSet<String>,
    /// Chat function name → `(namespace, sub-tool name)`.
    namespace_tools: std::collections::BTreeMap<String, (String, String)>,
    echo: Map<String, Value>,
}

/// How one chat tool call is returned to a Responses caller.
enum ReplyToolCall<'a> {
    /// A `custom_tool_call` item.
    Custom,
    /// A `function_call` item, naming a namespace sub-tool when `namespace`
    /// is set.
    Function {
        name: &'a str,
        namespace: Option<&'a str>,
    },
}

/// A request that declared no tools and set nothing: every Response field
/// at its default.
impl Default for ResponsesReplyContext {
    fn default() -> Self {
        Self::from_request(&Value::Null)
    }
}

impl ResponsesReplyContext {
    pub fn from_request(body: &Value) -> Self {
        let tools: &[Value] = body
            .get("tools")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let custom_tools = tools
            .iter()
            .filter(|t| t.get("type").and_then(Value::as_str) == Some("custom"))
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .map(str::to_string)
            .collect();
        Self {
            custom_tools,
            namespace_tools: namespace_tool_map(tools),
            echo: response_echo_fields(body),
        }
    }

    /// Echo `id` as the Response object's `previous_response_id` instead of
    /// the one the request carried.
    pub fn echo_previous_response_id(&mut self, id: &str) {
        self.echo
            .insert("previous_response_id".into(), Value::String(id.to_string()));
    }

    fn tool_call<'a>(&'a self, chat_name: &'a str) -> ReplyToolCall<'a> {
        if self.custom_tools.contains(chat_name) {
            return ReplyToolCall::Custom;
        }
        match self.namespace_tools.get(chat_name) {
            Some((namespace, name)) => ReplyToolCall::Function {
                name,
                namespace: Some(namespace),
            },
            None => ReplyToolCall::Function {
                name: chat_name,
                namespace: None,
            },
        }
    }
}

/// The chat function names a model may call a namespace sub-tool by, each
/// mapped to `(namespace, sub-tool name)`: the flattened name it was
/// offered under, and — when no top-level function and no other namespace
/// uses it — the sub-tool's bare name, which a model sometimes answers with
/// instead. A flattened name that collides with a top-level function was
/// never offered (see [`responses_tools_to_chat`]) and maps to nothing, so
/// a call to that function stays a plain `function_call`.
fn namespace_tool_map(tools: &[Value]) -> std::collections::BTreeMap<String, (String, String)> {
    let top_level = top_level_function_names(tools);
    let members: Vec<(String, String)> = tools
        .iter()
        .filter(|t| t.get("type").and_then(Value::as_str) == Some("namespace"))
        .flat_map(|t| {
            let namespace = t.get("name").and_then(Value::as_str).unwrap_or_default();
            namespace_members(t).filter_map(move |(_, member, _)| {
                let name = member.get("name").and_then(Value::as_str)?;
                Some((namespace.to_string(), name.to_string()))
            })
        })
        .collect();
    let mut map = std::collections::BTreeMap::new();
    for (namespace, name) in &members {
        let chat_name = namespace_chat_tool_name(namespace, name);
        if !top_level.contains(chat_name.as_str()) {
            map.insert(chat_name, (namespace.clone(), name.clone()));
        }
    }
    for (namespace, name) in &members {
        let unique = members.iter().filter(|(_, n)| n == name).count() == 1;
        if unique && !top_level.contains(name.as_str()) {
            map.insert(name.clone(), (namespace.clone(), name.clone()));
        }
    }
    map
}

/// A custom tool's grammar, rendered for the tail of its description. Empty
/// when the tool carries no `format.definition`.
fn custom_tool_grammar_suffix(format: Option<&Value>) -> String {
    let Some(definition) = format
        .and_then(|f| f.get("definition"))
        .and_then(Value::as_str)
        .filter(|d| !d.is_empty())
    else {
        return String::new();
    };
    let syntax = format
        .and_then(|f| f.get("syntax"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    format!("\n\nFormat:\n```{syntax}\n{definition}\n```")
}

/// Translate Responses-API `tool_choice` to the provider-neutral OpenAI
/// chat shape every provider bridge translates onwards:
///
///   * `"auto"` / `"none"` / `"required"` pass through
///   * `{type:"function", name}`, `{type:"custom", name}`,
///     `{type:"tool", name}` → `{type:"function", function:{name}}`
///   * `{type:"allowed_tools", mode:"required"|"auto"}` → the bare mode;
///     chat has no way to restrict the model to a subset of the tools it
///     was given, so the subset itself is dropped
///   * `{type:"any"}` → `"required"`
///   * a choice naming a hosted tool type, or anything else → `None`, so
///     the field stays off the wire
fn responses_tool_choice_to_chat(tc: &Value) -> Option<Value> {
    match tc {
        Value::String(s) => Some(Value::String(s.clone())),
        Value::Object(o) => match o.get("type").and_then(|v| v.as_str())? {
            "function" | "custom" | "tool" => {
                let name = o.get("name").and_then(|v| v.as_str())?;
                // A namespace sub-tool was offered under its flattened name.
                let name = match o
                    .get("namespace")
                    .and_then(Value::as_str)
                    .filter(|ns| !ns.is_empty())
                {
                    Some(namespace) => namespace_chat_tool_name(namespace, name),
                    None => name.to_string(),
                };
                Some(json!({"type": "function", "function": {"name": name}}))
            }
            "any" => Some(Value::String("required".to_string())),
            "allowed_tools" => match o.get("mode").and_then(|v| v.as_str())? {
                mode @ ("auto" | "required") => {
                    tracing::debug!(
                        %mode,
                        "narrowing allowed_tools to its mode: the chat bridge cannot restrict the model to a subset of the tools"
                    );
                    Some(Value::String(mode.to_string()))
                }
                _ => None,
            },
            other => {
                tracing::debug!(
                    tool_choice = %other,
                    "dropping tool_choice on the chat bridge: no chat equivalent"
                );
                None
            }
        },
        _ => None,
    }
}

/// Build the non-streaming Responses-API response object from a bridge
/// [`ChatResponse`]. `requested_model` is echoed back (not the upstream
/// id). `created_at` is a unix timestamp stamped by the caller. `reply`
/// carries what the request declared (see [`ResponsesReplyContext`]).
pub fn chat_response_to_responses_json(
    resp: &ChatResponse,
    requested_model: &str,
    created_at: i64,
    reply: &ResponsesReplyContext,
) -> Value {
    let (status, incomplete_reason) = responses_status(&resp.finish_reason);
    let output = build_output_items(
        resp.message.reasoning_text().as_deref(),
        resp.message.text().as_deref(),
        resp.message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array()),
        reply,
    );
    response_resource(
        reply,
        ResponseState {
            id: &format!("resp_{}", Uuid::new_v4().simple()),
            created_at,
            model: requested_model,
            status,
            output: Value::Array(output),
            usage: responses_usage_json(&resp.usage),
            incomplete_reason,
            error: None,
            service_tier: resp.service_tier.as_ref().and_then(|t| t.openai_value()),
        },
    )
}

/// The per-response half of a Response object; the request half comes
/// from [`ResponsesReplyContext`].
struct ResponseState<'a> {
    id: &'a str,
    created_at: i64,
    model: &'a str,
    status: &'a str,
    output: Value,
    /// `null` until the response has finished, and for a failed one.
    usage: Value,
    incomplete_reason: Option<&'static str>,
    /// `(code, message)` of a failed response.
    error: Option<(&'a str, &'a str)>,
    /// The tier an OpenAI-shape upstream reported serving on. Another
    /// protocol's tier is not in the Responses vocabulary, so it is never
    /// passed here.
    service_tier: Option<&'a str>,
}

/// A complete Response object — the full top-level field set the Responses
/// API defines, on every object the bridge emits (the non-streaming body
/// and the `response` of every lifecycle event), so a client that
/// validates the object against the API's schema accepts it.
fn response_resource(reply: &ResponsesReplyContext, state: ResponseState<'_>) -> Value {
    let mut obj = reply.echo.clone();
    obj.insert("id".to_string(), json!(state.id));
    obj.insert("object".to_string(), json!("response"));
    obj.insert("created_at".to_string(), json!(state.created_at));
    obj.insert(
        "completed_at".to_string(),
        if state.status == "completed" {
            json!(chrono::Utc::now().timestamp())
        } else {
            Value::Null
        },
    );
    obj.insert("status".to_string(), json!(state.status));
    obj.insert("model".to_string(), json!(state.model));
    obj.insert(
        "service_tier".to_string(),
        json!(state.service_tier.unwrap_or("default")),
    );
    obj.insert("output".to_string(), state.output);
    obj.insert("usage".to_string(), state.usage);
    obj.insert(
        "incomplete_details".to_string(),
        state
            .incomplete_reason
            .map_or(Value::Null, |reason| json!({"reason": reason})),
    );
    obj.insert(
        "error".to_string(),
        state.error.map_or(
            Value::Null,
            |(code, message)| json!({"code": code, "message": message}),
        ),
    );
    Value::Object(obj)
}

/// The top-level Response fields that describe the request rather than the
/// generation: the caller's own value where it sent one, the API's default
/// (or `null`) where it did not.
fn response_echo_fields(body: &Value) -> Map<String, Value> {
    let get = |key: &str| body.get(key).filter(|v| !v.is_null());
    let string_or_null = |key: &str| {
        get(key)
            .filter(|v| v.is_string())
            .cloned()
            .unwrap_or(Value::Null)
    };
    let int_or_null = |key: &str| {
        get(key)
            .filter(|v| v.is_u64())
            .cloned()
            .unwrap_or(Value::Null)
    };
    let number_or = |key: &str, default: Value| {
        get(key)
            .filter(|v| v.is_number())
            .cloned()
            .unwrap_or(default)
    };
    let bool_or = |key: &str, default: bool| {
        get(key)
            .filter(|v| v.is_boolean())
            .cloned()
            .unwrap_or(json!(default))
    };
    let string_or = |key: &str, default: &str| {
        get(key)
            .filter(|v| v.is_string())
            .cloned()
            .unwrap_or(json!(default))
    };

    let mut m = Map::new();
    m.insert("instructions".into(), string_or_null("instructions"));
    m.insert(
        "previous_response_id".into(),
        string_or_null("previous_response_id"),
    );
    m.insert(
        "tools".into(),
        Value::Array(
            get("tools")
                .and_then(Value::as_array)
                .map(|tools| tools.iter().map(echo_tool).collect())
                .unwrap_or_default(),
        ),
    );
    m.insert(
        "tool_choice".into(),
        get("tool_choice").cloned().unwrap_or(json!("auto")),
    );
    m.insert("truncation".into(), string_or("truncation", "disabled"));
    m.insert(
        "parallel_tool_calls".into(),
        bool_or("parallel_tool_calls", true),
    );
    m.insert("text".into(), echo_text(get("text")));
    m.insert("temperature".into(), number_or("temperature", json!(1.0)));
    m.insert("top_p".into(), number_or("top_p", json!(1.0)));
    m.insert(
        "presence_penalty".into(),
        number_or("presence_penalty", json!(0.0)),
    );
    m.insert(
        "frequency_penalty".into(),
        number_or("frequency_penalty", json!(0.0)),
    );
    m.insert(
        "top_logprobs".into(),
        get("top_logprobs")
            .filter(|v| v.is_u64())
            .cloned()
