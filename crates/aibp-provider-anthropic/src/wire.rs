//! Anthropic `/v1/messages` wire shapes.
//!
//! Reference: <https://docs.anthropic.com/en/api/messages>
//!
//! Key differences from OpenAI that this module handles:
//!
//! - System prompt is a top-level `system` field, not a message with
//!   `role: "system"` — we collapse all leading system messages into one
//!   string (or an array of text blocks when the caller sent typed
//!   blocks, so `cache_control` markers survive) and forward it there.
//! - Only `user` and `assistant` roles on the wire. `tool` messages from
//!   ChatFormat are rejected at the bridge boundary rather than being
//!   silently re-classified.
//! - Content is an array of blocks — we emit a single `{"type":"text",…}`
//!   block per message (typed caller blocks forward their text blocks
//!   verbatim) and read the concatenation of text blocks on the way back.
//! - `max_tokens` is required by Anthropic. We default to a safe ceiling
//!   when the client didn't set one, but log the fallback so operators
//!   can tune the default if desired.
//! - Streaming events are typed (`message_start`, `content_block_delta`,
//!   …). We only emit a `ChatChunk` when a delta carries content or a
//!   stop reason — other events just advance internal state.

use std::borrow::Cow;

use aibp_core::MappedEffort;
use aibp_gateway::content_part::{
    check_tool_result_parts, display_uri, parse_part, part_error, ContentPart, Media, MediaKind,
    MediaSource,
};
use aibp_gateway::media_fetch::FetchedMedia;
use aibp_gateway::structured_output::{
    apply_schema_limits, json_schema_from_response_format, seal_object_schemas,
    ANTHROPIC_SCHEMA_LIMITS, JSON_TOOL_DESCRIPTION, JSON_TOOL_NAME,
};
use aibp_gateway::{
    BridgeError, CacheCreationTtl, ChatChunk, ChatDelta, ChatFormat, ChatMessage, ChatResponse,
    FinishReason, Role, ServiceTier, UsageStats,
};
use serde::{Deserialize, Serialize};

/// Anthropic requires a non-zero `max_tokens`. Clients that omit it get
/// this ceiling — generous enough to cover normal completions, conservative
/// enough that a runaway prompt doesn't burn tokens silently.
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

/// The top-level `system` field — Anthropic accepts a plain string or an
/// array of text content blocks, documented as equivalent shapes
/// (<https://docs.anthropic.com/en/api/messages#parameter-system>).
///
/// The gateway emits the string form whenever every system message came
/// in as plain text (byte-identical to what it has always sent), and
/// switches to the block-array form only when a caller's system message
/// itself carried typed blocks — whose block-level fields (notably
/// `cache_control` prompt-cache markers) must survive translation
/// (AIBP-Cloud#1110 Gap A).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<serde_json::Value>),
}

impl AnthropicSystem {
    /// Attach a `cache_control` marker to the last system block,
    /// promoting the string form to a single text block so the marker
    /// has somewhere to live. Skips an empty/whitespace-only last block
    /// (a blank system prompt promotes to `{"type":"text","text":""}`),
    /// which Anthropic rejects with a 400 — see [`is_empty_text_block`].
    fn mark_last_block(&mut self, marker: serde_json::Value) {
        if let AnthropicSystem::Text(s) = self {
            let text = std::mem::take(s);
            *self =
                AnthropicSystem::Blocks(vec![serde_json::json!({"type": "text", "text": text})]);
        }
        if let AnthropicSystem::Blocks(blocks) = self {
            if let Some(obj) = blocks
                .last_mut()
                .filter(|b| !is_empty_text_block(b))
                .and_then(|b| b.as_object_mut())
            {
                obj.insert("cache_control".into(), marker);
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicRequest<'a> {
    pub model: &'a str,
    pub messages: Vec<AnthropicMessage<'a>>,
    pub max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<AnthropicSystem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    pub stream: bool,
    /// Tools spec translated from the caller's OpenAI-shape `tools`
    /// (when present in `extra`). The gateway emits Anthropic's
    /// shape per <https://docs.anthropic.com/en/api/messages>:
    /// `{name, description, input_schema}`. `None` when the caller
    /// didn't request tools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
    /// `tool_choice` translated from OpenAI's shape per
    /// <https://platform.openai.com/docs/api-reference/chat/create#chat-create-tool_choice>
    /// to Anthropic's per
    /// <https://docs.anthropic.com/en/api/messages#parameter-tool_choice>:
    ///   "auto"|"none"|"required"           → `{type:<same>}` ("required" → "any")
    ///   {type:"function",function:{name}}  → `{type:"tool", name}`
    /// Forwarding the OpenAI shape verbatim would 400 the upstream.
    /// `None` when the caller didn't set tool_choice (and we strip
    /// it from `extra` to avoid double-emit / shape mismatch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    /// Caller's other extra fields (excluding `tools`, which is
    /// translated above). Anthropic-incompatible OpenAI-only fields
    /// here would cause a 400 upstream — operators are expected to
    /// configure their gateway client to send shape-appropriate
    /// extras. Trade-off: forward-compatibility with new Anthropic
    /// fields > strict filtering.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicMessage<'a> {
    pub role: &'a str,
    /// Polymorphic content blocks — text and `tool_result` blocks
    /// emit different shapes per
    /// <https://docs.anthropic.com/en/api/messages>. Stored as
    /// owned `Value` so OpenAI `Role::Tool` messages can be
    /// translated into Anthropic `{type:"tool_result", tool_use_id,
    /// content}` without lifetime gymnastics.
    pub content: Vec<serde_json::Value>,
    #[serde(skip)]
    _lifetime: std::marker::PhantomData<&'a ()>,
}

impl<'a> AnthropicMessage<'a> {
    /// Single-text-block message (the common case for
    /// system/user/assistant turns without tool use).
    pub(crate) fn text(role: &'a str, text: &'a str) -> Self {
        Self {
            role,
            content: vec![serde_json::json!({"type": "text", "text": text})],
            _lifetime: std::marker::PhantomData,
        }
    }

    /// Anthropic tool_result block per
    /// <https://docs.anthropic.com/en/api/messages#example-of-tool-use>.
    /// Translates the OpenAI `{role:"tool", tool_call_id, content}`
    /// turn so agent-loop round-trips work — without this, the
    /// caller's tool-result reply 400s at the Anthropic upstream.
    pub(crate) fn tool_result(
        tool_use_id: &str,
        content: &str,
        cache_control: Option<&serde_json::Value>,
    ) -> Self {
        let mut block = serde_json::json!({
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": content,
        });
        if let Some(marker) = cache_control {
            block["cache_control"] = marker.clone();
        }
        Self {
            role: "user",
            content: vec![block],
            _lifetime: std::marker::PhantomData,
        }
    }

    /// Message content built from already-translated Anthropic content
    /// blocks. Degrades to a single empty text block when there are none,
    /// because Anthropic rejects an empty `content` array.
    pub(crate) fn from_blocks(role: &'a str, mut content: Vec<serde_json::Value>) -> Self {
        if content.is_empty() {
            content.push(serde_json::json!({"type": "text", "text": ""}));
        }
        Self {
            role,
            content,
            _lifetime: std::marker::PhantomData,
        }
    }

    /// Assistant turn replayed from conversation history, carrying its
    /// text (when any) plus any OpenAI-shape `tool_calls` translated into
    /// Anthropic `tool_use` blocks. An agent loop replays the assistant's
    /// prior tool calls before sending the matching tool results; without
    /// translating `tool_calls` here the following `tool_result` would
    /// reference a `tool_use` the upstream never saw and 400. When the
    /// caller sent typed content blocks, their text blocks map 1:1
    /// (preserving `cache_control` markers) instead of the
    /// flattened text. Empty content with no tool calls degrades to an
    /// empty text block so the message isn't dropped (Anthropic rejects
    /// an empty `content` array).
    pub(crate) fn assistant(
        text: &str,
        blocks: Option<&[serde_json::Value]>,
        tool_calls: Option<&[serde_json::Value]>,
    ) -> Self {
        let mut content: Vec<serde_json::Value> = match blocks {
            Some(blocks) => anthropic_text_blocks(blocks),
            None => Vec::new(),
        };
        if content.is_empty() && !text.is_empty() {
            content.push(serde_json::json!({"type": "text", "text": text}));
        }
        if let Some(tcs) = tool_calls {
            content.extend(tool_use_blocks_from_openai(tcs));
        }
        if content.is_empty() {
            content.push(serde_json::json!({"type": "text", "text": ""}));
        }
        Self {
            role: "assistant",
            content,
            _lifetime: std::marker::PhantomData,
        }
    }
}

/// Forward the `{type:"text", …}` blocks of an OpenAI-shape content
/// array onto the Anthropic wire. Two guarantees per block:
///
/// * **Marker fidelity** — the fields Anthropic accepts on a text block
///   (`text`, `cache_control`, `citations`) forward unchanged, so a
///   caller's prompt-cache markers survive translation with their
///   block positions intact.
/// * **Clean-block guarantee** — everything else is dropped, matching
///   what the flattened-text path always guaranteed: stray caller
///   metadata (e.g. an OpenAI streaming `index` replayed from assembled
///   history) 400s at Anthropic's strict request validator, and
///   degenerate blocks (missing or whitespace-only `text`) are rejected
///   per-block upstream — both previously vanished in the flatten, so
///   forwarding them would break requests that worked before.
///
/// Serves system and assistant turns, which this translation keeps to
/// text; a user turn's media goes through [`anthropic_user_blocks`].
fn anthropic_text_blocks(blocks: &[serde_json::Value]) -> Vec<serde_json::Value> {
    blocks
        .iter()
        .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
        .filter_map(anthropic_text_block)
        .collect()
}

/// One OpenAI `text` part as an Anthropic text block, under the two
/// guarantees [`anthropic_text_blocks`] describes; `None` for a
/// degenerate one.
fn anthropic_text_block(block: &serde_json::Value) -> Option<serde_json::Value> {
    const KEEP: &[&str] = &["type", "text", "cache_control", "citations"];
    block
        .get("text")
        .and_then(|t| t.as_str())
        .filter(|t| !t.trim().is_empty())?;
    let kept: serde_json::Map<String, serde_json::Value> = block
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, _)| KEEP.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Some(serde_json::Value::Object(kept))
}

/// Whether the upstream reads an image or document from a URL itself
/// (Anthropic's `url` source). Claude on Vertex AI and on Amazon Bedrock
/// does not, so there the bridge has the gateway download the URL first
/// ([`aibp_gateway::media_fetch`]); a URL it did not download is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaUrls {
    Accepted,
    /// Refused; carries the upstream's name for the error message.
    Refused(&'static str),
}

/// A user turn's content parts as Anthropic blocks, in the caller's
/// order: text under [`anthropic_text_block`]'s rules, images and PDFs as
/// `image` / `document` blocks. A part Claude cannot take is a 400 naming
/// it, never a block silently left out.
fn anthropic_user_blocks(
    blocks: &[serde_json::Value],
    message_index: usize,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<Vec<serde_json::Value>, TranslateError> {
    let mut out = Vec::with_capacity(blocks.len());
    for (part_index, block) in blocks.iter().enumerate() {
        let invalid = |reason: &str| {
            TranslateError::InvalidContent(part_error(message_index, part_index, reason))
        };
        match parse_part(block).map_err(|r| invalid(&r))? {
            ContentPart::Text(_) => out.extend(anthropic_text_block(block)),
            ContentPart::Media(media) => {
                let mut translated =
                    anthropic_media_block(&media, urls, fetched).map_err(|r| invalid(&r))?;
                if let Some(marker) = block.get("cache_control") {
                    translated["cache_control"] = marker.clone();
                }
                out.push(translated);
            }
            ContentPart::Unsupported(ty) => {
                return Err(invalid(&format!(
                    "content part type {ty:?} is not supported for Claude models"
                )));
            }
        }
    }
    Ok(out)
}

/// Which Claude content block a media type travels as: `image` or
/// `document` (PDF). Anything else is the 400 sentence. Shared with the
/// Bedrock Converse rail, which serves the same Claude models.
pub fn claude_media_kind(mime_type: &str) -> Result<&'static str, String> {
    match mime_type {
        m if m.starts_with("image/") => Ok("image"),
        "application/pdf" => Ok("document"),
        m if m.starts_with("audio/") => Err("Claude models do not accept audio input".into()),
        m => Err(format!(
            "Claude models accept images and PDF documents, not {m:?}"
        )),
    }
}

/// Whether a media part needs the gateway to download its URL before it
/// can reach an upstream whose URL handling is `urls`: always where the
/// upstream reads no URL, and for `http://` where it reads only
/// `https://`.
pub fn anthropic_needs_fetch(media: &Media<'_>, urls: MediaUrls) -> bool {
    matches!(media.source, MediaSource::Uri { .. })
        && (matches!(urls, MediaUrls::Refused(_))
            || media.source.scheme().as_deref() == Some("http"))
}

/// One media part as an Anthropic `image` or `document` block.
fn anthropic_media_block(
    media: &Media<'_>,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<serde_json::Value, String> {
    if let MediaSource::Uri { uri, .. } = &media.source {
        if let Some(download) = fetched.take(uri) {
            let kind = claude_media_kind(&download.mime_type)?;
            return Ok(serde_json::json!({
                "type": kind,
                "source": {
                    "type": "base64",
                    "media_type": download.mime_type,
                    "data": download.data.into_base64(),
                },
            }));
        }
    }
    match &media.source {
        MediaSource::Inline { mime_type, data } => {
            let kind = claude_media_kind(mime_type)?;
            Ok(serde_json::json!({
                "type": kind,
                "source": {"type": "base64", "media_type": mime_type, "data": data},
            }))
        }
        MediaSource::Uri { uri, mime_type, .. } => {
            if let MediaUrls::Refused(upstream) = urls {
                return Err(format!(
                    "{upstream} does not read media from a URL, and the gateway did not \
                     download {}; send the content inline as a base64 data: URL",
                    display_uri(uri)
                ));
            }
            if media.source.scheme().as_deref() != Some("https") {
                return Err(format!(
                    "Claude models read only https:// URLs, and the gateway did not download \
                     {}; send the content inline as a base64 data: URL",
                    display_uri(uri)
                ));
            }
            let kind = match (mime_type.as_deref(), media.kind) {
                (Some("application/pdf"), _) | (None, MediaKind::File) => "document",
                (Some(m), _) if m.starts_with("image/") => "image",
                (None, MediaKind::Image) => "image",
                (Some(m), _) => {
                    return Err(format!(
                        "Claude models accept images and PDF documents, not {m:?}"
                    ));
                }
                (None, MediaKind::Audio) => {
                    return Err("Claude models do not accept audio input".into());
                }
            };
            Ok(serde_json::json!({
                "type": kind,
                "source": {"type": "url", "url": uri},
            }))
        }
    }
}

/// Translate an array of OpenAI-shape `tool_calls`
/// (`{id, type:"function", function:{name, arguments}}`, `arguments` a
/// JSON string) into Anthropic `tool_use` content blocks
/// (`{type:"tool_use", id, name, input}`, `input` the parsed arguments
/// object). Entries missing an id or name are skipped; arguments that
/// don't parse to an object degrade to `{}`. Shared by the request-history
/// path ([`AnthropicMessage::assistant`]) and the response path
/// ([`chat_response_into_anthropic_json`]).
fn tool_use_blocks_from_openai(tool_calls: &[serde_json::Value]) -> Vec<serde_json::Value> {
    tool_calls
        .iter()
        .filter_map(|tc| {
            let id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())?;
            let name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .filter(|s| !s.is_empty())?;
            let input = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                .filter(|v| v.is_object())
                .unwrap_or(serde_json::json!({}));
            let mut block = serde_json::json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input,
            });
            if let Some(marker) = tc.get("cache_control") {
                block["cache_control"] = marker.clone();
            }
            Some(block)
        })
        .collect()
}

/// Merge adjacent messages that share a role by concatenating their
/// content blocks. Anthropic requires strictly alternating user/assistant
/// turns; a multi-turn tool loop (or parallel tool calls) produces
/// consecutive same-role turns — e.g. several `tool_result` replies, each
/// a `user` turn — that the upstream rejects with "messages: roles must
/// alternate" unless folded into one message.
fn merge_consecutive_roles(messages: Vec<AnthropicMessage<'_>>) -> Vec<AnthropicMessage<'_>> {
    let mut merged: Vec<AnthropicMessage<'_>> = Vec::with_capacity(messages.len());
    for msg in messages {
        match merged.last_mut() {
            Some(last) if last.role == msg.role => last.content.extend(msg.content),
            _ => merged.push(msg),
        }
    }
    merged
}

#[derive(Debug, thiserror::Error)]
pub enum TranslateError {
    #[error("tool message missing tool_call_id field")]
    MissingToolCallId,
    /// A content part Claude cannot take; the message is the 400 sentence.
    #[error("{0}")]
    InvalidContent(String),
}

/// Split the gateway's flat ChatFormat into Anthropic's (system, messages)
/// shape. Developer messages always join Anthropic's top-level system
/// field, including when interleaved with conversation turns. Consecutive
/// plain-text system messages at the head are
/// concatenated with a blank line into the string form, matching how
/// users typically compose multi-paragraph system prompts in the OpenAI
/// format; when any head system message carried typed content blocks,
/// the whole system prompt switches to Anthropic's block-array form so
/// block-level fields (`cache_control` prompt-cache markers) survive —
/// see [`AnthropicSystem`].
///
/// Role::Tool turns translate to Anthropic's `{role:"user", content:
/// [{type:"tool_result", tool_use_id, content}]}` shape per
/// <https://docs.anthropic.com/en/api/messages> so agent-loop turn 2
/// (caller sends the tool's output back to the model) round-trips.
pub fn split_system<'a>(
    req: &'a ChatFormat,
) -> Result<(Option<AnthropicSystem>, Vec<AnthropicMessage<'a>>), TranslateError> {
    split_system_with(req, MediaUrls::Accepted, &FetchedMedia::default())
}

/// [`split_system`] for an upstream whose handling of media URLs is
/// `urls`, with the media URLs the gateway already downloaded for it.
pub fn split_system_with<'a>(
    req: &'a ChatFormat,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<(Option<AnthropicSystem>, Vec<AnthropicMessage<'a>>), TranslateError> {
    let mut system_msgs: Vec<&'a ChatMessage> = Vec::new();
    let mut messages: Vec<AnthropicMessage<'a>> = Vec::new();
    let mut seen_non_system = false;

    for (index, m) in req.messages.iter().enumerate() {
        // Nothing on this wire carries replayed reasoning, so a turn that
        // holds only that would become an empty text block, which the
        // upstream rejects. The user turns it separated fold together
        // below.
        if m.is_reasoning_only() {
            continue;
        }
        match m.role {
            Role::System => {
                if seen_non_system {
                    // System messages interleaved with user/assistant
                    // turns don't map cleanly; append as a user turn to
                    // preserve semantics without silently dropping them.
                    messages.push(marked_turn(user_turn(m, index, urls, fetched)?, m));
                } else {
                    system_msgs.push(m);
                }
            }
            Role::Developer => {
                // Anthropic has no positional developer role. Keep the
                // instruction at system authority instead of rewriting it as
                // a user turn, even when that requires lifting it out of the
                // conversational sequence.
                system_msgs.push(m);
            }
            Role::User => {
                seen_non_system = true;
                messages.push(marked_turn(user_turn(m, index, urls, fetched)?, m));
            }
            Role::Assistant => {
                seen_non_system = true;
                let tool_calls = m
                    .extra
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map(Vec::as_slice);
                if let Some(calls) = tool_calls {
                    check_history_tool_calls(calls, index)?;
                }
                messages.push(marked_turn(
                    AnthropicMessage::assistant(
                        &m.content_str(),
                        m.content_blocks.as_deref(),
                        tool_calls,
                    ),
                    m,
                ));
            }
            Role::Tool | Role::Function => {
                seen_non_system = true;
                let tool_use_id = m
                    .tool_call_id
                    .as_deref()
                    .ok_or(TranslateError::MissingToolCallId)?;
                check_tool_result_parts(m, index).map_err(TranslateError::InvalidContent)?;
                messages.push(AnthropicMessage::tool_result(
                    tool_use_id,
                    &m.content_str(),
                    tool_message_cache_control(m),
                ));
            }
        }
    }

    // Fold consecutive same-role turns so the alternating-role invariant
    // Anthropic enforces holds for multi-turn tool loops and parallel
    // tool calls.
    Ok((
        build_system(&system_msgs),
        merge_consecutive_roles(messages),
    ))
}

/// A replayed assistant `tool_calls[]` entry needs the `id` its tool
/// result answers and the function `name` Claude's `tool_use` block
/// requires; without either the turn cannot be written.
fn check_history_tool_calls(
    calls: &[serde_json::Value],
    index: usize,
) -> Result<(), TranslateError> {
    for (i, call) in calls.iter().enumerate() {
        let present = |v: Option<&serde_json::Value>| {
            v.and_then(serde_json::Value::as_str)
                .is_some_and(|s| !s.is_empty())
        };
        if !present(call.get("id")) {
            return Err(TranslateError::InvalidContent(format!(
                "messages[{index}].tool_calls[{i}].id is required"
            )));
        }
        if !present(call.get("function").and_then(|f| f.get("name"))) {
            return Err(TranslateError::InvalidContent(format!(
                "messages[{index}].tool_calls[{i}].function.name is required"
            )));
        }
    }
    Ok(())
}

/// A message-level `cache_control` marker — written beside a message's
/// `content` rather than on one of its parts, the form a caller with
/// string content has to use. It marks the message's last block.
pub fn message_cache_control(m: &ChatMessage) -> Option<&serde_json::Value> {
    m.extra.get("cache_control")
}

/// Put `marker` on the last block unless that block carries its own or is
/// a blank text block, which Anthropic refuses a marker on.
fn mark_last_block(blocks: &mut [serde_json::Value], marker: Option<&serde_json::Value>) {
    let Some(marker) = marker else { return };
    if let Some(obj) = blocks
        .last_mut()
        .filter(|b| !is_empty_text_block(b) && b.get("cache_control").is_none())
        .and_then(|b| b.as_object_mut())
    {
        obj.insert("cache_control".into(), marker.clone());
    }
}

/// `turn` with the message-level marker `m` carries on its last block.
fn marked_turn<'a>(mut turn: AnthropicMessage<'a>, m: &ChatMessage) -> AnthropicMessage<'a> {
    mark_last_block(&mut turn.content, message_cache_control(m));
    turn
}

/// The `cache_control` marker a `role:"tool"` message carries: its own, or
/// the one on any of its content parts — the result travels as a single
/// block, so either places the breakpoint after it.
pub fn tool_message_cache_control(m: &ChatMessage) -> Option<&serde_json::Value> {
    m.extra.get("cache_control").or_else(|| {
        m.content_blocks
            .as_deref()?
            .iter()
            .find_map(|part| part.get("cache_control"))
    })
}

/// A user-role turn: the caller's typed content blocks translated by
/// [`anthropic_user_blocks`] (preserving `cache_control` markers), else
/// the single-text-block shape from the flattened text.
fn user_turn<'a>(
    m: &'a ChatMessage,
    index: usize,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<AnthropicMessage<'a>, TranslateError> {
    Ok(match m.content_blocks.as_deref() {
        Some(blocks) => AnthropicMessage::from_blocks(
            "user",
            anthropic_user_blocks(blocks, index, urls, fetched)?,
        ),
        // No blocks: the text is the stored string.
        None => AnthropicMessage::text("user", m.content.as_deref().unwrap_or("")),
    })
}

/// Collapse the leading system messages into the top-level `system`
/// field. All-plain-text input keeps the historical `"\n\n"`-joined
/// string form byte-for-byte; any block-carrying message switches the
/// whole prompt to the block-array form, plain parts becoming their own
/// text blocks in order. Falls back to the string form when no text
/// block survives (e.g. image-only blocks), matching the flattened-text
/// behavior for that degenerate input.
fn build_system(system_msgs: &[&ChatMessage]) -> Option<AnthropicSystem> {
    if system_msgs.is_empty() {
        return None;
    }
    let joined = || {
        system_msgs
            .iter()
            .map(|m| m.content_str())
            .collect::<Vec<_>>()
            .join("\n\n")
    };
    if system_msgs
        .iter()
        .all(|m| m.content_blocks.is_none() && message_cache_control(m).is_none())
    {
        return Some(AnthropicSystem::Text(joined()));
    }
    let blocks: Vec<serde_json::Value> = system_msgs
        .iter()
        .flat_map(|m| {
            let mut blocks = match m.content_blocks.as_deref() {
                Some(blocks) => anthropic_text_blocks(blocks),
                None => vec![serde_json::json!({"type": "text", "text": m.content_str()})],
            };
            mark_last_block(&mut blocks, message_cache_control(m));
            blocks
        })
        .collect();
    if blocks.is_empty() {
        return Some(AnthropicSystem::Text(joined()));
    }
    Some(AnthropicSystem::Blocks(blocks))
}

pub fn build_request<'a>(
    req: &'a ChatFormat,
    upstream_model: &'a str,
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage<'a>>,
    stream: bool,
) -> Result<AnthropicRequest<'a>, BridgeError> {
    // Pull `tools` and `tool_choice` out of the caller's extras and
    // translate to Anthropic shape; everything else passes through
    // verbatim. Forwarding the OpenAI tool_choice shape would 400
    // upstream — the field is removed from `extra` even when the
    // translation returns None (e.g. unrecognised value), to avoid
    // a shape-mismatch double-emit. `tool_choice` is also dropped when
    // no tool survives translation: upstream rejects the field without
    // an accompanying `tools` list (AIBP-Cloud#1614).
    let mut extras = req.extra.clone();
    // `stream_options` is read by the gateway, which renders the usage
    // chunk itself; the Messages API has no such parameter and rejects it.
    extras.remove("stream_options");
    // OpenAI's newer name for the output cap; it outranks `max_tokens` when
    // both are sent. A value that is not a token count is left for the
    // upstream to reject.
    let max_tokens = match extras.remove("max_completion_tokens") {
        None | Some(serde_json::Value::Null) => req.max_tokens,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    BridgeError::InvalidRequest(
                        "max_completion_tokens must be a non-negative integer no larger than \
                         4294967295"
                            .into(),
                    )
                })?,
        ),
    };
    translate_stop_to_anthropic(&mut extras)?;
    translate_openai_only_fields(&mut extras);
    if let Some(top_k) = req.top_k {
        extras.entry("top_k").or_insert(top_k.into());
    }
    let budget_max_tokens = write_thinking_budget(req, &mut extras);
    let mut tools = extras
        .remove("tools")
        .and_then(translate_openai_tools_to_anthropic);
    let requested_tool_choice = extras.remove("tool_choice");
    if tools.is_none() && requested_tool_choice.is_some() {
        tracing::debug!("dropping tool_choice: no tool survived translation to Anthropic");
    }
    // Anthropic spells "one tool call at a time" as a member of
    // `tool_choice`, not as a top-level field: the OpenAI key is always
    // consumed here, or it would ride `extra` onto the body and be
    // rejected as an unknown parameter.
    let serial_tool_calls = extras
        .remove("parallel_tool_calls")
        .as_ref()
        .and_then(serde_json::Value::as_bool)
        == Some(false);
    let client_set_tool_choice = tool_choice_states_a_preference(requested_tool_choice.as_ref());
    let translated_tool_choice = match requested_tool_choice {
        Some(choice) => translate_openai_tool_choice_to_anthropic(choice)?,
        None => None,
    };
    let mut tool_choice = tools.as_ref().and(translated_tool_choice);
    if serial_tool_calls && tools.is_some() {
        // The flag is a member of `tool_choice`, so with no translated
        // choice to carry it — the caller sent none, or sent one this
        // bridge discards — it rides Anthropic's own default. That keeps
        // the caller's "one call at a time" even when their choice went
        // nowhere, and `auto` is what Anthropic would have applied
        // anyway. `none` is left alone: it forbids tool calls outright,
        // so there is no parallelism to disable and Anthropic rejects
        // the pair.
        let carrier = tool_choice.get_or_insert_with(|| serde_json::json!({"type": "auto"}));
        if carrier.get("type").and_then(|t| t.as_str()) != Some("none") {
            if let Some(obj) = carrier.as_object_mut() {
                obj.insert("disable_parallel_tool_use".to_string(), true.into());
            }
        }
    }
    let thinking_max_tokens =
        translate_reasoning_effort_to_anthropic(&mut extras, upstream_model, max_tokens)?
            .or(budget_max_tokens);
    // `response_format` is the OpenAI spelling of structured outputs. It
    // has no top-level Anthropic counterpart, so it is always consumed
    // here — riding `extra` onto the body would be rejected as an unknown
    // parameter. What it becomes instead depends on the target model; see
    // [`StructuredOutput`]. It reaches this bridge from a chat caller and
    // from the `/v1/responses` translation of `text.format`.
    let structured_output = structured_output_for(req, upstream_model);
    extras.remove("response_format");
    match structured_output {
        StructuredOutput::None => {}
        StructuredOutput::Native(schema) => {
            let format = serde_json::json!({"type": "json_schema", "schema": schema});
            match extras.get_mut("output_config") {
                // `output_config` is a carrier shared with `effort` and
                // `task_budget`; merge beside whatever is already there.
                // A `format` the caller sent natively is the more
                // specific statement of the same setting and wins.
                Some(serde_json::Value::Object(config)) => {
                    config.entry("format").or_insert(format);
                }
                // Not an object: Anthropic rejects the shape either way,
                // and replacing it would lose what the caller meant.
                Some(_) => {}
                None => {
                    extras.insert(
                        "output_config".to_string(),
                        serde_json::json!({"format": format}),
                    );
                }
            }
        }
        StructuredOutput::Tool(schema) => {
            tools.get_or_insert_with(Vec::new).push(serde_json::json!({
                "name": JSON_TOOL_NAME,
                "description": JSON_TOOL_DESCRIPTION,
                "input_schema": schema,
            }));
            // Forcing the tool is what makes the reply JSON rather than a
            // suggestion the model may ignore. Two things outrank it: a
            // `tool_choice` the caller set themselves, and extended
            // thinking, which Anthropic rejects outright beside a forced
            // choice. Both leave the synthetic tool on offer under the
            // model's own `auto`.
            let thinking_enabled = extras
                .get("thinking")
                .and_then(|t| t.get("type"))
                .and_then(|t| t.as_str())
                .is_some_and(|t| t != "disabled");
            if !client_set_tool_choice && !thinking_enabled {
                tool_choice = Some(serde_json::json!({"type": "tool", "name": JSON_TOOL_NAME}));
            }
        }
    }
    Ok(AnthropicRequest {
        model: upstream_model,
        messages,
        max_tokens: max_tokens
            .or(thinking_max_tokens)
            .unwrap_or(DEFAULT_MAX_TOKENS),
        system,
        temperature: req.temperature,
        top_p: req.top_p,
        stream,
        tools,
        tool_choice,
        extra: extras,
    })
}

/// Write the exact [`ChatFormat::thinking_budget_tokens`] a `/v1/messages`
/// caller sent as Claude's `thinking` block, in place of the
/// `reasoning_effort` tier bucketed from it, which would only approximate
/// it. A `thinking` the caller sent in the chat body wins. Returns the
/// `max_tokens` such a request needs when the caller sent none: Anthropic
/// requires it above the budget.
pub fn write_thinking_budget(
    req: &ChatFormat,
    extras: &mut serde_json::Map<String, serde_json::Value>,
) -> Option<u32> {
    let budget = req.thinking_budget_tokens?;
    if extras.contains_key("thinking") {
        return None;
    }
    extras.remove("reasoning_effort");
    extras.insert(
        "thinking".into(),
        serde_json::json!({"type": "enabled", "budget_tokens": budget}),
    );
    Some(
        u32::try_from(budget)
            .unwrap_or(u32::MAX)
            .saturating_add(DEFAULT_MAX_TOKENS),
    )
}

/// OpenAI Chat Completions request fields with no Anthropic Messages slot.
/// Each is dropped on the way to Claude; a field this list does not name
/// is either translated by [`build_request`] or not an OpenAI field at all
/// — an Anthropic-native field a caller put in a chat body on purpose —
/// and is forwarded as sent.
const OPENAI_ONLY_FIELDS: &[&str] = &[
    "audio",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "modalities",
    "n",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "prompt_cache_retention",
    "seed",
    "store",
    "top_logprobs",
    "verbosity",
    "web_search_options",
];

/// Drop the OpenAI-only fields and write the OpenAI fields Anthropic names
/// differently into their Anthropic slots:
///
/// - `user` / `safety_identifier` → `metadata.user_id`, the identifier
///   Anthropic uses for the same abuse attribution. OpenAI's precedence
///   picks the one: a non-empty `safety_identifier`, else `user`. Neither
///   key reaches Claude as itself.
/// - `metadata` keeps only `user_id`, its one Anthropic member; OpenAI's
///   stored-completion tags have nowhere to go.
fn translate_openai_only_fields(extras: &mut serde_json::Map<String, serde_json::Value>) {
    for key in OPENAI_ONLY_FIELDS {
        extras.remove(*key);
    }
    let mut user_id = None;
    if let Some(metadata) = extras.remove("metadata") {
        user_id = metadata.get("user_id").filter(|v| !v.is_null()).cloned();
    }
    let user = extras.remove("user").filter(|v| !v.is_null());
    let safety_identifier = extras.remove("safety_identifier").filter(|v| !v.is_null());
    let identifier = match safety_identifier {
        Some(serde_json::Value::String(s)) if s.is_empty() => {
            user.or(Some(serde_json::Value::String(s)))
        }
        Some(sid) => Some(sid),
        None => user,
    };
    if let Some(user_id) = user_id.or(identifier) {
        extras.insert("metadata".into(), serde_json::json!({ "user_id": user_id }));
    }
}

/// OpenAI's `stop` (a string or an array of strings) as Anthropic's
/// `stop_sequences`, which takes an array only. A `stop_sequences` the
/// caller sent natively wins. `null` and an empty array set nothing; any
/// other shape stays as sent, for the upstream to reject.
fn translate_stop_to_anthropic(
    extras: &mut serde_json::Map<String, serde_json::Value>,
) -> Result<(), BridgeError> {
    let sequences = match extras.remove("stop") {
        None | Some(serde_json::Value::Null) => return Ok(()),
        Some(serde_json::Value::String(s)) => serde_json::Value::Array(vec![s.into()]),
        Some(serde_json::Value::Array(items)) if items.is_empty() => return Ok(()),
        Some(serde_json::Value::Array(items)) if items.iter().all(|i| i.is_string()) => {
            serde_json::Value::Array(items)
        }
        Some(_) => {
            return Err(BridgeError::InvalidRequest(
                "stop must be a string or an array of strings".into(),
            ))
        }
    };
    extras
        .entry("stop_sequences".to_string())
        .or_insert(sequences);
    Ok(())
}

/// Whether the client stated a `tool_choice` of their own, which the
/// structured-output tool route must yield to.
///
/// Any value counts, `"auto"` included. `auto` is not an absence of
/// intent: it is the client saying the model decides, and a client
/// running an agent loop sends it alongside its own tools on every
/// turn. Forcing the synthetic tool there would mean those tools could
/// never be called for as long as `response_format` is set — the loop
/// would simply stop working. The gateway forces only when the client
/// left the choice unstated entirely.
///
/// An explicit JSON `null` counts as unstated: it is the wire spelling
/// of "unset" that SDKs emit for an absent optional, and nothing
/// downstream makes a choice out of it either — the translation maps it
/// to no `tool_choice` at all. Reading it as a preference would leave a
/// request that asks for JSON, forces nothing and states nothing, so
/// the model answers in prose.
pub fn tool_choice_states_a_preference(tool_choice: Option<&serde_json::Value>) -> bool {
    tool_choice.is_some_and(|choice| !choice.is_null())
}

/// Where a request's OpenAI `response_format` lands on the Anthropic wire.
///
/// Anthropic has two ways to get JSON out of a model and they are not
/// interchangeable: `output_config.format` constrains decoding but only
/// the newest Claude families accept it, while a forced tool call works
/// on every model that supports tools at all — including the non-Claude
/// models served behind Anthropic-compatible endpoints. The target
/// model's name picks between them; see
/// [`supports_native_structured_output`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructuredOutput {
    /// Nothing goes on the wire: the caller sent no `response_format`, or
    /// sent one carrying no schema (`{"type":"json_object"}`, which has
    /// no Anthropic counterpart on either path — Anthropic's JSON
    /// controls are schema-driven).
    None,
    /// `output_config.format` — the model's own structured-output field.
    Native(serde_json::Value),
    /// A synthetic [`JSON_TOOL_NAME`] tool whose input *is* the answer;
    /// the reply is translated back into content by
    /// [`unwrap_json_tool_call`].
    Tool(serde_json::Value),
}

/// Decide what the request's `response_format` becomes for
/// `upstream_model`. Pure, so the bridge can ask the same question again
/// on the streaming path without rebuilding the body.
pub fn structured_output_for(req: &ChatFormat, upstream_model: &str) -> StructuredOutput {
    let Some(schema) = req
        .extra
        .get("response_format")
        .and_then(response_format_schema)
    else {
        return StructuredOutput::None;
    };
    if supports_native_structured_output(upstream_model) {
        StructuredOutput::Native(schema)
    } else {
        StructuredOutput::Tool(schema)
    }
}

/// Pull the JSON schema out of an OpenAI `response_format`, sealed over
/// its properties. Anthropic requires every object in the schema to carry
/// `additionalProperties: false` on both paths — the native field rejects
/// an open object outright, and a tool `input_schema` that leaves one
/// open invites the model to invent members — so the schema is sealed
/// regardless of the caller's `strict` flag.
///
/// `required` is left exactly as the caller wrote it. Anthropic treats it
/// as an ordinary JSON Schema keyword: a property left out stays optional
/// and merely sorts after the required ones in the output. Promoting
/// every property, the way OpenAI strict mode does, would make a caller's
/// optional field mandatory on this provider and nowhere else.
/// [`anthropic_output_format_to_response_format`] going the other way is
/// the one direction that does promote, because the `response_format` it
/// emits declares `strict: true`.
fn response_format_schema(response_format: &serde_json::Value) -> Option<serde_json::Value> {
    let mut schema = json_schema_from_response_format(response_format)?;
    seal_object_schemas(&mut schema);
    // Anthropic compiles the schema into a decoding grammar and 400s on
    // any keyword outside its documented subset, so the constraints it
    // cannot take are moved into the descriptions the model reads.
    apply_schema_limits(&mut schema, &ANTHROPIC_SCHEMA_LIMITS);
    Some(schema)
}

/// Whether `model` names a Claude family that accepts Anthropic's native
/// structured-output control, `output_config.format`. That is Claude 4.5
/// and later: `claude-{sonnet,opus,haiku}-4-5`, every `claude-*-4-6` and
/// above, and every `claude-*-5*`.
///
/// The gateway holds only the operator-supplied upstream model name — it
/// has no capability map — so the family version is read off the name.
/// Anthropic has used two orderings (`claude-3-5-haiku-…` and
/// `claude-sonnet-4-5-…`), so the version is the first one- or two-digit
/// segment rather than a fixed position; the trailing release date is
/// eight digits and so can never be mistaken for a minor, which is what
/// keeps `claude-sonnet-4-20250514` at 4.0. `@` splits alongside `-` for
/// the `claude-sonnet-4-5@20250929` spelling.
///
/// Everything this returns `false` for — older Claude families, unparsable
/// names, and every non-Claude name reached through an
/// Anthropic-compatible endpoint — takes the tool path, which needs no
/// capability beyond tool calling.
pub fn supports_native_structured_output(model: &str) -> bool {
    claude_family_version(model).is_some_and(|version| version >= (4, 5))
}

/// The `(major, minor)` family version a Claude model name carries
/// (`claude-sonnet-4-5-20250929` is `(4, 5)`), `None` for a name that is
/// not one.
pub fn claude_family(model: &str) -> Option<(u32, u32)> {
    claude_family_version(model)
}

fn claude_family_version(model: &str) -> Option<(u32, u32)> {
    let lowered = model.trim().to_ascii_lowercase();
    let segments: Vec<&str> = lowered.split(['-', '@']).collect();
    if segments.first()? != &"claude" {
        return None;
    }
    // A version segment is one or two digits; anything longer is a
    // release date (`20250514`) or a build id, never a family number.
    fn is_version(s: &str) -> bool {
        (1..=2).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
    }
    let major_at = segments.iter().position(|s| is_version(s))?;
    let major: u32 = segments[major_at].parse().ok()?;
    let minor = segments
        .get(major_at + 1)
        .filter(|s| is_version(s))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Some((major, minor))
}

/// Rewrite an OpenAI-shape `reasoning_effort` into Anthropic's thinking
/// controls, the mirror of [`reasoning_effort_for`]. The field is always
/// consumed: forwarding it verbatim reaches `/v1/messages` as an unknown
/// top-level parameter (AIBP-Cloud#1474).
///
/// The target is `output_config.effort`, except on the Claude families
/// that reject it with a 400 — Haiku 4.5, Sonnet 4.5 and every family
/// before 4.5 (see [`rejects_effort_parameter`]). Those take a
/// `thinking.budget_tokens` block instead, sized per tier. Anthropic
/// requires `max_tokens` above the budget, so the return value is the
/// `max_tokens` such a request must carry when the caller sent none: the
/// budget plus [`DEFAULT_MAX_TOKENS`]. A caller's own `max_tokens` is
/// never changed; the budget is capped below it instead, and a
/// `max_tokens` too small for Anthropic's minimum budget leaves thinking
/// off.
///
/// On the effort path `thinking` is left alone: a caller asking for a
/// depth tier has said nothing about which thinking mode it wants.
///
/// An effort the caller expressed natively always wins, being the more
/// specific statement of the same setting. That means `output_config.effort`
/// specifically, not the presence of an `output_config`: the object also
/// carries `format` and `task_budget`, and treating it as an effort
/// declaration would drop the tier of any request that sent one of those.
/// On the budget path a native `thinking` block wins the same way.
pub fn translate_reasoning_effort_to_anthropic(
    extras: &mut serde_json::Map<String, serde_json::Value>,
    model: &str,
    max_tokens: Option<u32>,
) -> Result<Option<u32>, BridgeError> {
    let Some(effort) = extras.remove("reasoning_effort") else {
        return Ok(None);
    };
    let effort = match &effort {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Null => return Ok(None),
        _ => {
            return Err(BridgeError::InvalidRequest(
                "reasoning_effort must be a string".into(),
            ))
        }
    };
    Ok(reasoning_effort_into_anthropic(
        extras, effort, model, max_tokens,
    ))
}

fn reasoning_effort_into_anthropic(
    extras: &mut serde_json::Map<String, serde_json::Value>,
    effort: &str,
    model: &str,
    max_tokens: Option<u32>,
) -> Option<u32> {
    // A caller who natively turned thinking off has already stated the
    // depth, so the alias adds nothing — and pairing a tier with it
    // would build a request Anthropic rejects above `high`, naming an
    // `output_config` the caller never sent. `reasoning_effort_for`
    // resolves the same pair the same way in the other direction.
    if extras
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(|t| t.as_str())
        == Some("disabled")
    {
        return None;
    }
    let has_native_effort = extras
        .get("output_config")
        .and_then(|config| config.as_object())
        .is_some_and(|config| config.contains_key("effort"));
    // `none` has no Anthropic tier — it asks for no reasoning at all,
    // which is the `disabled` thinking mode. An effort the caller set
    // natively is their statement about depth, and disabling thinking
    // beside it would contradict it; Anthropic also rejects `disabled`
    // above the `high` tier, so the pair can 400 outright.
    if effort == "none" {
        if !has_native_effort && !extras.contains_key("thinking") {
            extras.insert(
                "thinking".to_string(),
                serde_json::json!({"type": "disabled"}),
            );
        }
        return None;
    }
    if rejects_effort_parameter(model) {
        if has_native_effort || extras.contains_key("thinking") {
            return None;
        }
        return insert_thinking_budget(extras, effort, max_tokens);
    }
    // Anthropic's vocabulary has no `minimal`; `low` is its floor.
    let tier = match effort {
        "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" => "xhigh",
        "max" => "max",
        other => {
            tracing::debug!(
                reasoning_effort = %other,
                "dropping unrecognised reasoning_effort on Anthropic dispatch"
            );
            return None;
        }
    };
    match extras.get_mut("output_config") {
        // `output_config` is a carrier: a caller who sent one for
        // `format` or `task_budget` has said nothing about effort, so
        // the tier merges in beside them. Only an `effort` they set
        // themselves outranks it.
        Some(serde_json::Value::Object(config)) => {
            config.entry("effort").or_insert_with(|| tier.into());
        }
        // Not an object: whatever the caller meant, replacing it would
        // lose it. Anthropic rejects the shape either way.
        Some(_) => {}
        None => {
            extras.insert(
                "output_config".to_string(),
                serde_json::json!({"effort": tier}),
            );
        }
    }
    None
}

/// Whether `model` names a Claude family that rejects
/// `output_config.effort`: Anthropic documents effort support from
/// Opus 4.5 and Sonnet 4.6 on, so Haiku 4.5, Sonnet 4.5 and every
/// earlier family answer it with a 400. A name with no readable Claude
/// version is not one of them.
pub fn rejects_effort_parameter(model: &str) -> bool {
    match claude_family_version(model) {
        Some(version) if version < (4, 5) => true,
        Some((4, 5)) => !model.to_ascii_lowercase().contains("opus"),
        _ => false,
    }
}

/// Add the `thinking.budget_tokens` block for an effort tier, returning
/// the `max_tokens` the request needs when the caller sent none.
fn insert_thinking_budget(
    extras: &mut serde_json::Map<String, serde_json::Value>,
    effort: &str,
    max_tokens: Option<u32>,
) -> Option<u32> {
    let Some(budget) = thinking_budget_for(effort, max_tokens) else {
        tracing::debug!(
            reasoning_effort = %effort,
            "dropping reasoning_effort on Anthropic dispatch: no thinking budget for it"
        );
        return None;
    };
    extras.insert(
        "thinking".to_string(),
        serde_json::json!({"type": "enabled", "budget_tokens": budget.budget_tokens}),
    );
    budget.required_max_tokens
}

/// The thinking budget an effort tier asks for on a Claude family that
/// rejects `output_config.effort` (see [`rejects_effort_parameter`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkingBudget {
    pub budget_tokens: u32,
    /// The `max_tokens` the request must carry: `Some` only when the
    /// caller sent none, since Anthropic requires it above the budget.
    pub required_max_tokens: Option<u32>,
}

/// Size the thinking budget for an effort tier: minimal/low 1024,
/// medium 2048, high 4096, xhigh 8192, max 16384. Without a caller
/// `max_tokens` the request needs the budget plus [`DEFAULT_MAX_TOKENS`];
/// a caller's own `max_tokens` is kept and the budget capped below it.
/// `None` for an unrecognised tier, or when `max_tokens` is too small for
/// Anthropic's minimum budget, in which case thinking stays off.
pub fn thinking_budget_for(effort: &str, max_tokens: Option<u32>) -> Option<ThinkingBudget> {
    let budget = match effort {
        "minimal" | "low" => 1024,
        "medium" => 2048,
        "high" => 4096,
        "xhigh" => 8192,
        "max" => 16384,
        _ => return None,
    };
    Some(match max_tokens {
        None => ThinkingBudget {
            budget_tokens: budget,
            required_max_tokens: Some(budget + DEFAULT_MAX_TOKENS),
        },
        Some(max) if max <= MIN_THINKING_BUDGET_TOKENS => return None,
        Some(max) => ThinkingBudget {
            budget_tokens: budget.min(max - 1),
            required_max_tokens: None,
        },
    })
}

/// The smallest `thinking.budget_tokens` Anthropic accepts.
const MIN_THINKING_BUDGET_TOKENS: u32 = 1024;

/// Inject a pair of prompt-cache breakpoints into a request that carries
/// none of its own — one on the last system block, one on the last
/// content block of the final message — so the stable tools+system
/// prefix and the whole conversation prefix are cached
/// (<https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching>).
///
/// Standing down entirely when the caller already supplied any
/// `cache_control` marker (on system, messages, or tools) is deliberate:
/// it never overrides the caller's own strategy, and it is what keeps the
/// request within Anthropic's four-breakpoint cap — this function adds at
/// most two markers, and only to a request that had zero.
///
/// `ttl` is the wire value for the injected markers (`5m` or `1h`); `5m`
/// is emitted as the bare `{"type":"ephemeral"}` Anthropic treats as the
/// five-minute default. A *below-minimum-length* prompt is a documented
/// silent no-op upstream, so no length gate is applied — but an *empty*
/// text block is a different case Anthropic rejects with a 400
/// (`cache_control cannot be set for empty text blocks`), so the marker
/// is never attached to one. The empty-text degrade shape is reachable
/// on the final turn (an image-only user message flattens to a single
/// `{"type":"text","text":""}` block) and on a blank system prompt.
pub fn inject_cache_breakpoints(req: &mut AnthropicRequest<'_>, ttl: &str) {
    if request_has_cache_control(req) {
        return;
    }
    let marker = cache_control_marker(ttl);
    if let Some(system) = req.system.as_mut() {
        system.mark_last_block(marker.clone());
    }
    if let Some(block) = req
        .messages
        .last_mut()
        .and_then(|m| m.content.last_mut())
        .filter(|b| !is_empty_text_block(b))
        .and_then(|b| b.as_object_mut())
    {
        block.insert("cache_control".into(), marker);
    }
}

/// The breakpoint TTL (`5m` / `1h`) the Model's `auto_prompt_caching` asks
/// the gateway to inject at, or `None` while it is off. One reading for
/// every Claude rail — the Anthropic API, Claude on Vertex AI, and Claude on
/// Amazon Bedrock through InvokeModel or Converse — so they cannot disagree
/// about when injection applies.
pub fn auto_prompt_caching_ttl(model: &aibp_core::Model) -> Option<&'static str> {
    model
        .auto_prompt_caching
        .as_ref()
        .filter(|apc| apc.enabled)
        .map(|apc| apc.ttl_or_default().as_wire_str())
}

/// Apply the Model's `auto_prompt_caching` setting to an outbound Anthropic
/// Messages body: [`inject_cache_breakpoints`] at its TTL, or nothing while
/// it is off.
pub fn apply_auto_prompt_caching(req: &mut AnthropicRequest<'_>, model: &aibp_core::Model) {
    if let Some(ttl) = auto_prompt_caching_ttl(model) {
        inject_cache_breakpoints(req, ttl);
    }
}

/// Keep only the `cache_control` sub-fields `keep` accepts, on every block
/// of an Anthropic Messages body a marker can sit on: system blocks, tool
/// definitions, message content blocks, and the items of a `tool_result`'s
/// content. For a platform that refuses sub-fields the Anthropic API takes
/// (`scope`, and whatever it adds next).
pub fn retain_cache_control_fields(body: &mut serde_json::Value, keep: impl Fn(&str) -> bool) {
    fn items(v: Option<&mut serde_json::Value>) -> impl Iterator<Item = &mut serde_json::Value> {
        v.and_then(|v| v.as_array_mut()).into_iter().flatten()
    }
    let sanitize = |block: &mut serde_json::Value| {
        if let Some(cc) = block
            .get_mut("cache_control")
            .and_then(|c| c.as_object_mut())
        {
            cc.retain(|k, _| keep(k));
        }
    };
    for block in items(body.get_mut("system")) {
        sanitize(block);
    }
    for block in items(body.get_mut("tools")) {
        sanitize(block);
    }
    for message in items(body.get_mut("messages")) {
        for block in items(message.get_mut("content")) {
            for item in items(block.get_mut("content")) {
                sanitize(item);
            }
            sanitize(block);
        }
    }
}

/// Whether a content block is a text block with empty or whitespace-only
/// text. Anthropic rejects `cache_control` on such a block with a 400
/// (`cache_control cannot be set for empty text blocks`), so the
/// injector must skip it — it cannot be cached anyway.
fn is_empty_text_block(block: &serde_json::Value) -> bool {
    block.get("type").and_then(|t| t.as_str()) == Some("text")
        && block
            .get("text")
            .and_then(|t| t.as_str())
            .is_none_or(|t| t.trim().is_empty())
}

/// The marker written by [`inject_cache_breakpoints`]. `1h` carries the
/// explicit `ttl`; `5m` (and any other value) uses the bare ephemeral
/// form that defaults to five minutes.
fn cache_control_marker(ttl: &str) -> serde_json::Value {
    if ttl == "1h" {
        serde_json::json!({"type": "ephemeral", "ttl": "1h"})
    } else {
        serde_json::json!({"type": "ephemeral"})
    }
}

/// Whether the request already carries any caller-supplied `cache_control`
/// marker on a system block, a message content block, or a tool
/// definition — the stand-down signal for [`inject_cache_breakpoints`].
/// The string-form system prompt cannot carry a marker, so only the
/// block form is scanned.
fn request_has_cache_control(req: &AnthropicRequest<'_>) -> bool {
    let system_marked = matches!(&req.system, Some(AnthropicSystem::Blocks(b)) if b.iter().any(block_has_cache_control));
    system_marked
        || req
            .messages
            .iter()
            .any(|m| m.content.iter().any(block_has_cache_control))
        || req
            .tools
            .as_ref()
            .is_some_and(|tools| tools.iter().any(block_has_cache_control))
}

fn block_has_cache_control(block: &serde_json::Value) -> bool {
    block.get("cache_control").is_some()
}

/// Translate the caller's OpenAI-shape `tools` array into
/// Anthropic's tools-spec shape on the outbound axis. Field mapping
/// per <https://platform.openai.com/docs/api-reference/chat/create#chat-create-tools>
/// and <https://docs.anthropic.com/en/api/messages#parameter-tools>:
///
///   OpenAI                                    Anthropic
///   {type: "function",                        {name,
///    function: {name, description,             description,
///               parameters}}                   input_schema}
///
/// Only `type: "function"` tools translate today; OpenAI's other
/// tool kinds (`code_interpreter`, `file_search`, …) have no
/// Anthropic equivalent and are dropped silently. Returns `None`
/// when the input isn't an array or when no entries translated —
/// keeping the field absent from the upstream wire shape so
/// Anthropic doesn't reject for empty-tools.
pub fn translate_openai_tools_to_anthropic(
    tools: serde_json::Value,
) -> Option<Vec<serde_json::Value>> {
    let arr = tools.as_array()?;
    let translated: Vec<serde_json::Value> = arr
        .iter()
        .filter_map(|t| {
            // OpenAI: `{type: "function", function: {name, description,
            // parameters}}`. Skip entries that don't fit this shape
            // (defensive — non-function tools have no Anthropic mapping).
            if t.get("type").and_then(|v| v.as_str()) != Some("function") {
                return None;
            }
            let function = t.get("function")?.as_object()?;
            let name = function.get("name")?.as_str()?;
            let mut anthropic_tool = serde_json::Map::new();
            anthropic_tool.insert("name".into(), name.into());
            if let Some(desc) = function.get("description") {
                anthropic_tool.insert("description".into(), desc.clone());
            }
            if let Some(strict) = function.get("strict").filter(|v| !v.is_null()) {
                anthropic_tool.insert("strict".into(), strict.clone());
            }
