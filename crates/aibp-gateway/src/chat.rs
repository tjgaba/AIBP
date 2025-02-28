//! Provider-agnostic chat request / response types.
//!
//! The gateway normalises every client request into a [`ChatFormat`] and
//! hands it to whichever [`crate::bridge::Bridge`] implementation matches
//! the target provider. The response shape (either a full [`ChatResponse`]
//! or a stream of [`ChatChunk`]s) is symmetric: providers emit the normalised
//! form and the proxy layer re-encodes into whatever the client expects
//! (defaulting to OpenAI-compatible JSON).
//!
//! These types are deliberately a superset of OpenAI's shape because that
//! is the most permissive of the four providers we're targeting; fields
//! that don't map cleanly to a specific upstream become the provider's
//! responsibility to drop or translate.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Role of a chat message. Provider bridges are responsible for preserving
/// roles that their upstream accepts and translating the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
    /// The deprecated function-calling result turn (`role: "function"`,
    /// with `name` and `content`). OpenAI-wire upstreams receive it as is;
    /// every other bridge sees it as a `tool` result through
    /// [`crate::tool_calls::legacy_functions_as_tools`].
    Function,
}

impl Role {
    /// Whether the message is an instruction from the application rather
    /// than a conversation turn. `developer` is OpenAI's newer spelling of
    /// `system`, so anything that treats system messages specially must
    /// treat developer messages the same way.
    pub fn is_instruction(self) -> bool {
        matches!(self, Role::System | Role::Developer)
    }
}

/// One element of the OpenAI-shape `messages` array.
///
/// `deny_unknown_fields` is intentionally NOT applied here — OpenAI ships
/// new message-level fields regularly (`tool_calls` on assistant messages,
/// `refusal` since 2024-08, `audio` for the realtime/4o audio models) and
/// the standard OpenAI SDKs include them whenever they replay
/// conversation history. Rejecting them at the gateway breaks every user
/// that has had a tool round-trip in the conversation. Unknown fields
/// land in [`Self::extra`] via `flatten` so providers that care
/// (currently the OpenAI bridge) can forward them verbatim.
///
/// `content` accepts three wire shapes per
/// <https://platform.openai.com/docs/api-reference/chat/create>:
///   * a string (the common case);
///   * JSON `null` (OpenAI's assistant-with-tool_calls history shape);
///   * an array of typed content blocks
///     (`[{type: "text", text}, {type: "image_url", image_url: {url}}]` —
///     used by vision/multimodal callers).
///
/// We split the array form across two fields, and store its text once:
///   * [`Self::content`] holds the string of the non-array shapes (`None`
///     for `null`). For the array shape it is `None`: the text is the
///     concatenated text of the text blocks, derived on read by
///     [`Self::text`] / [`Self::content_str`] and emitted as `content` on
///     serialization, so a request carrying megabytes of text blocks does
///     not hold them twice. Read text through those accessors, never the
///     field. A bridge that builds its own request shape (Anthropic,
///     Gemini, Bedrock) translates the blocks through
///     [`crate::content_part`] instead of reading this text, so a non-text
///     part is converted or refused, never silently dropped.
///   * [`Self::content_blocks`] holds the **raw array** verbatim when
///     the caller sent the typed-block form. Bridges that DO support
///     content blocks (the OpenAI-compat bridge) forward this verbatim
///     to the upstream so vision input reaches OpenAI / Gemini /
///     DeepSeek upstreams unchanged.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "ChatMessageRaw")]
pub struct ChatMessage {
    pub role: Role,
    /// Assistant/text content. `Option<String>` (not `String`) so the
    /// OpenAI `string | null` shape round-trips faithfully: a `tool_calls`
    /// response upstream returns `content: null` and we must surface
    /// exactly `null` to the SDK caller, not `""` (#395). On the request
    /// path callers always send a string; `None` arises on the
    /// response-projection path, for an inbound `content: null` from a
    /// history-replay assistant message, and whenever the text is derived
    /// from [`Self::content_blocks`] (see the type docs).
    pub content: Option<String>,
    /// Raw content-block array when the caller sent
    /// `content: [{type, ...}, ...]`. `None` for the bare-string and
    /// `null` content shapes. Bridges that support content blocks
    /// (the OpenAI-compat bridge) forward this verbatim to upstream.
    /// The Anthropic /v1/messages inbound parse translates its own
    /// block types INTO this OpenAI-shaped array (#722); bridges that
    /// don't understand blocks consult only `content` (concatenated
    /// text).
    pub content_blocks: Option<Vec<Value>>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    /// Forward-compatible bag for OpenAI message fields the gateway
    /// doesn't model directly: `tool_calls`, `refusal`, `audio`, plus
    /// any future additions. Round-tripped verbatim so OpenAI
    /// conversation history replay works through the proxy without a
    /// schema bump every time OpenAI ships a new field.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Serialized with the text a block-array message derives written out as
/// `content`, exactly as when it was stored beside the blocks.
impl Serialize for ChatMessage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Wire<'a> {
            role: Role,
            #[serde(skip_serializing_if = "Option::is_none")]
            content: Option<std::borrow::Cow<'a, str>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            content_blocks: &'a Option<Vec<Value>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            name: &'a Option<String>,
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_call_id: &'a Option<String>,
            #[serde(skip_serializing_if = "serde_json::Map::is_empty", flatten)]
            extra: &'a serde_json::Map<String, serde_json::Value>,
        }
        Wire {
            role: self.role,
            content: self.text(),
            content_blocks: &self.content_blocks,
            name: &self.name,
            tool_call_id: &self.tool_call_id,
            extra: &self.extra,
        }
        .serialize(serializer)
    }
}

/// Wire-shape mirror for [`ChatMessage`]. The `content` field accepts
/// string OR null OR array per OpenAI's documented shape; we
/// deserialize through this struct and split into the `(text, blocks)`
/// pair on the way to [`ChatMessage`].
///
/// `content_blocks` is also accepted on the wire for round-trip
/// safety: the derived `Serialize` on [`ChatMessage`] emits both
/// `content` and `content_blocks` as separate top-level fields, so
/// re-deserialising must capture them both. (Without this, a cache
/// store-then-load round-trip would silently drop the typed blocks
/// into `extra` and the OpenAI bridge would forward only the
/// concatenated text, defeating vision.)
#[derive(Debug, Deserialize)]
struct ChatMessageRaw {
    role: Role,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    content_blocks: Option<Vec<Value>>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default, flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

impl TryFrom<ChatMessageRaw> for ChatMessage {
    type Error = String;

    fn try_from(raw: ChatMessageRaw) -> Result<Self, Self::Error> {
        let (content, derived_blocks) = split_content(raw.content)?;
        // If the wire form supplied `content_blocks` explicitly
        // (round-trip from a previous serialization), prefer it over
        // anything we'd derive from `content`. Otherwise use the
        // blocks extracted from the array-form of `content`.
        let content_blocks = raw.content_blocks.or(derived_blocks);
        let mut message = Self {
            role: raw.role,
            content,
            content_blocks,
            name: raw.name,
            tool_call_id: raw.tool_call_id,
            extra: raw.extra,
        };
        // A serialized block-array message (a cache round trip) carries the
        // derived text beside its blocks; it is not stored twice either.
        message.drop_derived_content();
        Ok(message)
    }
}

/// The text of a content-block array: the `text` of every `text` block,
/// concatenated.
pub fn blocks_text(blocks: &[Value]) -> String {
    blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|b| b.get("text").and_then(Value::as_str))
        .collect()
}

/// One text slot of a reasoning content part, and whether a non-empty
/// `signature` covers it. A signed slot must reach the upstream
/// byte-identical, so it may be judged but never rewritten.
pub struct ReasoningSlot<T> {
    pub text: T,
    pub signed: bool,
}

fn is_signed(v: &Value) -> bool {
    v.get("signature")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
}

/// Where a reasoning content part keeps its text, by shape:
/// Mistral's `{type: "thinking", thinking: [{type: "text", text}],
/// signature?}` and Databricks' `{type: "reasoning", summary:
/// [{type: "summary_text", text, signature?}]}` hold entries; an
/// Anthropic-shaped `{type: "thinking", thinking: "<text>", signature?}`
/// holds the text itself.
enum ReasoningShape {
    Entries(&'static str),
    Text,
}

fn reasoning_shape(part: &Value) -> Option<ReasoningShape> {
    let key = match part.get("type").and_then(Value::as_str)? {
        "thinking" => "thinking",
        "reasoning" => "summary",
        _ => return None,
    };
    match part.get(key)? {
        Value::Array(_) => Some(ReasoningShape::Entries(key)),
        Value::String(_) if key == "thinking" => Some(ReasoningShape::Text),
        _ => None,
    }
}

/// Any entry with a string `text`, whatever its `type`: the whole part is
/// forwarded verbatim, so an entry type this list did not name would
/// otherwise carry text past the scan.
fn is_reasoning_entry(entry: &Value) -> bool {
    entry.get("text").is_some_and(Value::is_string)
}

/// Whether `part` is a reasoning content part (see [`reasoning_part_slots`]).
pub fn is_reasoning_part(part: &Value) -> bool {
    reasoning_shape(part).is_some()
}

/// The text slots of one reasoning content part, empty for any other
/// part. The single parser of these shapes: every reader of replayed or
/// generated reasoning parts goes through this or its `_mut` twin.
pub fn reasoning_part_slots(part: &Value) -> Vec<ReasoningSlot<&str>> {
    let part_signed = is_signed(part);
    match reasoning_shape(part) {
        None => Vec::new(),
        Some(ReasoningShape::Text) => part["thinking"]
            .as_str()
            .map(|text| ReasoningSlot {
                text,
                signed: part_signed,
            })
            .into_iter()
            .collect(),
        Some(ReasoningShape::Entries(key)) => part[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|e| is_reasoning_entry(e))
            .filter_map(|e| {
                Some(ReasoningSlot {
                    text: e.get("text")?.as_str()?,
                    signed: part_signed || is_signed(e),
                })
            })
            .collect(),
    }
}

/// [`reasoning_part_slots`] with each `text` value borrowed mutably.
pub fn reasoning_part_slots_mut(part: &mut Value) -> Vec<ReasoningSlot<&mut Value>> {
    let part_signed = is_signed(part);
    match reasoning_shape(part) {
        None => Vec::new(),
        Some(ReasoningShape::Text) => part
            .get_mut("thinking")
            .map(|text| ReasoningSlot {
                text,
                signed: part_signed,
            })
            .into_iter()
            .collect(),
        Some(ReasoningShape::Entries(key)) => part[key]
            .as_array_mut()
            .into_iter()
            .flatten()
            .filter(|e| is_reasoning_entry(e))
            .filter_map(|e| {
                let signed = part_signed || is_signed(e);
                Some(ReasoningSlot {
                    text: e.get_mut("text")?,
                    signed,
                })
            })
            .collect(),
    }
}

/// The concatenated text of one reasoning content part, `None` when it is
/// not one or carries no text.
pub fn reasoning_part_text(part: &Value) -> Option<String> {
    let text: String = reasoning_part_slots(part)
        .into_iter()
        .map(|s| s.text)
        .collect();
    (!text.is_empty()).then_some(text)
}

/// Split a wire-form `content` value into the gateway's
/// `(extracted_text, raw_blocks)` representation:
///   * String → (Some(string), None)
///   * null → (None, None) — OpenAI's assistant-with-tool_calls history
///     shape per <https://platform.openai.com/docs/api-reference/chat/create>.
///     Preserved as `None` so it round-trips back to `null` (#395).
///   * Array → (Some(concatenated text from `{type:"text", text}`
///     blocks), Some(raw array)) — vision / multimodal input. Non-text
///     blocks (e.g. `image_url`) are skipped on the text-extraction path
///     but preserved verbatim in the raw array for forwarding.
///   * Anything else is not a `content` any OpenAI role takes, and is
///     refused rather than read as absent text.
fn split_content(v: Value) -> Result<(Option<String>, Option<Vec<Value>>), String> {
    match v {
        Value::String(s) => Ok((Some(s), None)),
        Value::Null => Ok((None, None)),
        // The text is derived from the blocks on read.
        Value::Array(blocks) => Ok((None, Some(blocks))),
        _ => Err("`content` must be a string, an array of content parts, or null".into()),
    }
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
        }
    }

    pub fn developer(content: impl Into<String>) -> Self {
        Self {
            role: Role::Developer,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
        }
    }

    /// A tool RESULT the caller replays. `tool_call_id` is left unset:
    /// the constructor exists for the scan-side views (`ChatFormat`s built
    /// only to be handed to the guardrail chain), which read role and text
    /// and never dispatch. A message built for dispatch must set the id
    /// itself — OpenAI rejects a `role: "tool"` message without one.
    pub fn tool(content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
        }
    }

    /// The message text: the stored string, else the text of the content
    /// blocks, else `None` (`content: null`).
    pub fn text(&self) -> Option<std::borrow::Cow<'_, str>> {
        match (&self.content, &self.content_blocks) {
            (Some(text), _) => Some(std::borrow::Cow::Borrowed(text)),
            (None, Some(blocks)) => Some(std::borrow::Cow::Owned(blocks_text(blocks))),
            (None, None) => None,
        }
    }

    /// The message text, treating absent (`null`) content as `""`. Use this
    /// for bridges/guardrails that need a plain string and for which the
    /// string-vs-null distinction is irrelevant.
    pub fn content_str(&self) -> std::borrow::Cow<'_, str> {
        self.text().unwrap_or(std::borrow::Cow::Borrowed(""))
    }

    /// The upstream's chain-of-thought: the `reasoning_content` slot, else
    /// the reasoning parts of an array `content` (see
    /// [`reasoning_part_slots`]). Every reader of an answer's reasoning goes through this.
    pub fn reasoning_text(&self) -> Option<std::borrow::Cow<'_, str>> {
        if let Some(text) = self
            .extra
            .get("reasoning_content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(std::borrow::Cow::Borrowed(text));
        }
        let text: String = self
            .content_blocks
            .iter()
            .flatten()
            .filter_map(reasoning_part_text)
            .collect();
        (!text.is_empty()).then_some(std::borrow::Cow::Owned(text))
    }

    /// Stop storing `content` when it is exactly the text the content
    /// blocks derive, so the text is held once. A `content` that says
    /// something else is kept as it is.
    pub fn drop_derived_content(&mut self) {
        if let (Some(text), Some(blocks)) = (&self.content, &self.content_blocks) {
            if *text == blocks_text(blocks) {
                self.content = None;
            }
        }
    }

    /// An assistant turn whose only payload is reasoning — the
    /// `reasoning_content` slot or reasoning content parts (see
    /// [`Self::reasoning_text`]): no text, no other content blocks, no
    /// tool calls. A client replaying a model's earlier chain-of-thought
    /// that no answer followed sends one (the `/v1/responses` bridge
    /// builds it from such a `reasoning` item). A bridge whose wire has no
    /// slot for replayed reasoning must skip it rather than render an
    /// empty assistant turn, which those upstreams reject.
    pub fn is_reasoning_only(&self) -> bool {
        matches!(self.role, Role::Assistant)
            && self.text().is_none_or(|t| t.is_empty())
            && self.content_blocks.iter().flatten().all(is_reasoning_part)
            && self
                .extra
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
            && self.reasoning_text().is_some()
    }
}

/// Normalised chat completion request.
///
/// `model` is the **public-facing** name from the Admin API (e.g.
/// `"my-gpt4"`), not the upstream model id. The gateway resolves this to
/// an `aibp_core::Model` before calling a Bridge; the Bridge receives
/// only the resolved [`crate::bridge::BridgeContext`] and translates the
/// `ChatFormat` to the provider's own request shape.
///
/// Unknown top-level fields are **not** rejected — OpenAI's API adds
/// params regularly (e.g. `top_k`, `seed`, `presence_penalty`), and each
/// Bridge is responsible for forwarding or ignoring them. Extras land in
/// the `extra` map via `#[serde(flatten)]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatFormat {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// `f64`, so the caller's decimal reaches the upstream as written
    /// (`0.7`, not `0.699999988`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Free-form extra fields the client sent. We don't strip unknown
    /// params at the gateway — each Bridge decides what to forward.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty", flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
    /// The gateway itself set `response_format.json_schema.strict` while
    /// translating another protocol's structured-output request, so the
    /// OpenAI edge owes the schema the closing strict mode demands. A
    /// `strict` the caller sent is theirs, and its schema goes out as
    /// written.
    #[serde(skip)]
    pub gateway_strict_schema: bool,
    /// `top_k` from a `/v1/messages` caller. The OpenAI wire has no such
    /// parameter, so it never rides `extra`; a bridge whose target takes a
    /// top-k slot writes it there (Claude `top_k`, Converse Claude / Nova,
    /// Gemini `topK`) and every other bridge leaves it unsent.
    #[serde(skip)]
    pub top_k: Option<u64>,
    /// The exact `thinking.budget_tokens` of a `/v1/messages` caller whose
    /// thinking is `enabled`. `extra.reasoning_effort` still carries the
    /// tier bucketed from it, for targets that take only a tier; a target
    /// with a token-budget slot (Claude `thinking.budget_tokens`, Gemini 2.5
    /// `thinkingBudget`) writes this exact budget instead of mapping the
    /// tier back to one.
    #[serde(skip)]
    pub thinking_budget_tokens: Option<u64>,
}

impl ChatFormat {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            extra: serde_json::Map::new(),
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
        }
    }

    pub fn is_streaming(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    /// The caller asked for `stream_options.include_usage`: a streamed
    /// response ends with one extra chunk carrying the usage, with an
    /// empty `choices` array, and no other chunk carries usage.
    pub fn include_usage(&self) -> bool {
        self.extra
            .get("stream_options")
            .and_then(|so| so.get("include_usage"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    }
}

/// Why a completion finished. Unknown upstream reasons collapse to
/// [`FinishReason::Other`] carrying the original string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ContentFilter,
    ToolCalls,
    Other(String),
}

/// Token usage stats from one upstream chat completion. The four
/// fine-grained counters that follow `total_tokens` carry the
/// provider-specific cache / reasoning detail used by cp-api's cost
/// formula (see `aibp-cloud:internal/dpmgr/dpstore/pricing.go`).
///
/// Provider-protocol mapping (the canonical comment lives in cp-api's
/// schema; mirrored here for grep-ability):
///
///   OpenAI Chat Completions response.usage:
///     prompt_tokens                              → prompt_tokens (TOTAL,
///                                                  includes cached_prompt)
///     completion_tokens                          → completion_tokens (TOTAL,
///                                                  includes reasoning)
///     prompt_tokens_details.cached_tokens        → cached_prompt_tokens
///     completion_tokens_details.reasoning_tokens → reasoning_tokens
///
///   Anthropic Messages API response.usage:
///     input_tokens                  → prompt_tokens (NON-cached input)
///     output_tokens                 → completion_tokens
///     cache_creation_input_tokens   → cache_creation_tokens
///     cache_read_input_tokens       → cache_read_tokens
///
/// Provider bridges that don't surface these (gemini, deepseek,
/// mistral, …) leave the four new counters at 0; cp-api treats 0 as
/// "no distinct rate" and falls back to the standard prompt /
/// completion price for that token class.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    /// OpenAI prompt-cache hit count. Subset of `prompt_tokens`.
    #[serde(default)]
    pub cached_prompt_tokens: u32,
    /// Raw OpenAI cache-write count; it is not additive to prompt tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,
    /// OpenAI o1/o3 reasoning tokens. Subset of `completion_tokens`.
    #[serde(default)]
    pub reasoning_tokens: u32,
    /// Anthropic cache_creation_input_tokens (cache write). Separate
    /// counter on top of input_tokens.
    #[serde(default)]
    pub cache_creation_tokens: u32,
    /// Anthropic cache_read_input_tokens (cache read). Separate
    /// counter on top of input_tokens.
    #[serde(default)]
    pub cache_read_tokens: u32,
    /// DeepSeek-native `prompt_cache_hit_tokens`, preserved verbatim
    /// for client passthrough (#542). The canonical `cached_prompt_tokens`
    /// above carries the *normalized* (OpenAI-shape) cache-hit count for
    /// all providers; this Option carries the raw provider-native field
    /// so a DeepSeek-aware client reading the native name still works.
    /// `None` for providers that don't emit it — distinct from a real
    /// `Some(0)` so the renderer only emits the field when the upstream
    /// actually sent it. Bounded allowlist, not arbitrary passthrough.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_hit_tokens: Option<u32>,
