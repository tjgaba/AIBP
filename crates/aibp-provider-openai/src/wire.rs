//! OpenAI chat-completions wire shapes.
//!
//! These mirror <https://platform.openai.com/docs/api-reference/chat>.
//! The gateway's own [`ChatFormat`](aibp_gateway::ChatFormat) is already
//! OpenAI-compatible, but we still serialise through a dedicated type so:
//!
//! 1. forward compatibility — OpenAI can add fields without forcing a
//!    breaking change on `ChatFormat`.
//! 2. deserialisation is strict where *we* read it (responses), loose
//!    where *they* read it (requests) — i.e. we accept extra fields
//!    from upstream but don't invent params.
//!
//! # Public surface
//!
//! The request/response/stream-chunk types and their conversion helpers
//! are `pub` (not `pub(crate)`) because **sibling provider crates** in
//! this workspace reuse them — Azure OpenAI Service's wire shape is
//! literally OpenAI chat-completions, so the
//! [`aibp-provider-azure-openai`](crate::aibp_provider_azure_openai)
//! crate parses Azure responses through these same types (Azure's
//! `prompt_filter_results` / `content_filter_results` extensions pass
//! through because none of the types set `deny_unknown_fields`). Future
//! OpenAI-compatible bridges (additional self-hosted endpoints, etc.)
//! follow the same pattern. The visibility is **not a public-SDK
//! stability promise**; it's an internal workspace contract. Embedding
//! types stay `pub(crate)` because they're scoped to
//! [`OpenAiBridge`](crate::OpenAiBridge) only until a sibling crate
//! needs them.

use aibp_gateway::{
    ChatChunk, ChatDelta, ChatFormat, ChatMessage, ChatResponse, EmbeddingObject, EmbeddingRequest,
    EmbeddingResponse, EmbeddingUsage, EmbeddingUsageSource, EmbeddingVector, FinishReason, Role,
    UsageStats,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiRequest<'a> {
    pub model: &'a str,
    pub messages: &'a [OpenAiMessage<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    pub stream: bool,
    /// `{"include_usage": true}` injected on streaming requests when the
    /// caller didn't set `stream_options` itself — OpenAI-protocol
    /// upstreams omit the terminal `usage` frame without it, which
    /// zeroed token telemetry for every streaming request whose client
    /// didn't ask (AIBP-Cloud#790). `None` whenever `extra` already
    /// carries a client-supplied `stream_options` (the flattened map
    /// wins; a typed duplicate would emit the key twice).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<serde_json::Value>,
    #[serde(flatten)]
    pub extra: &'a serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiMessage<'a> {
    pub role: &'a str,
    /// `content` accepts string OR typed-block array per OpenAI's
    /// vision spec; we forward whichever the caller sent. The
    /// `untagged` enum makes `OpenAiContent::Blocks([...])`
    /// serialise as a bare array and `OpenAiContent::Text("...")`
    /// as a bare string — matching the OpenAI wire shape. `None` is the
    /// JSON `null` an assistant turn with only tool calls carries.
    pub content: Option<OpenAiContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<&'a str>,
    /// Pass-through for OpenAI message-level fields the gateway
    /// doesn't model (`tool_calls`, `refusal`, `audio`, …). Mirrors
    /// `OpenAiRequest::extra` at the message level so conversation
    /// history with tool_call rounds round-trips to the upstream
    /// without the gateway having to model every OpenAI field.
    #[serde(flatten, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: &'a serde_json::Map<String, serde_json::Value>,
}

/// Wire-shape of an OpenAI message's `content` field. OpenAI accepts
/// either a string (text-only message) or an array of typed content
/// blocks (vision / multimodal); we forward whichever the gateway's
/// [`ChatMessage`] carried in. See
/// <https://platform.openai.com/docs/guides/vision>.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum OpenAiContent<'a> {
    Text(&'a str),
    Blocks(&'a [serde_json::Value]),
}

/// Build the upstream request from the gateway's normalised format.
///
/// `upstream_model` is the part after the `<provider>/` prefix from the
/// Model entity (e.g. `"gpt-4o"`, not `"openai/gpt-4o"`).
pub fn build_request<'a>(
    req: &'a ChatFormat,
    upstream_model: &'a str,
    messages: &'a [OpenAiMessage<'a>],
    stream: bool,
) -> OpenAiRequest<'a> {
    OpenAiRequest {
        model: upstream_model,
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        stream,
        stream_options: (stream && !req.extra.contains_key("stream_options"))
            .then(|| serde_json::json!({"include_usage": true})),
        extra: &req.extra,
    }
}

/// How an upstream Chat Completions endpoint represents developer
/// instructions. Canonical OpenAI receives the distinct `developer` role;
/// providers whose selected API contract does not define it are given the
/// broadly supported `system` role instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeveloperRoleMode {
    Preserve,
    MapToSystem,
}

pub fn messages_from(
    req: &ChatFormat,
    developer_role_mode: DeveloperRoleMode,
) -> Vec<OpenAiMessage<'_>> {
    req.messages
        .iter()
        .map(|m| OpenAiMessage {
            role: role_str(m.role, developer_role_mode),
            // Vision / multimodal callers send `content` as an array
            // of typed blocks; OpenAI accepts the array form natively
            // (no translation needed for OpenAI / Gemini-OpenAI-compat /
            // DeepSeek-OpenAI-compat upstreams). When present forward
            // the raw blocks verbatim; otherwise forward the bare
            // string. See `ChatMessage::content_blocks` doc.
            content: match (m.content_blocks.as_deref(), m.content.as_deref()) {
                (Some(blocks), _) => Some(OpenAiContent::Blocks(blocks)),
                // No blocks: the text is the stored string.
                (None, Some(text)) => Some(OpenAiContent::Text(text)),
                // An assistant's `content: null` goes out as `null`.
                (None, None) if m.role == Role::Assistant => None,
                (None, None) => Some(OpenAiContent::Text("")),
            },
            name: m.name.as_deref(),
            tool_call_id: m.tool_call_id.as_deref(),
            extra: &m.extra,
        })
        .collect()
}

fn role_str(role: Role, developer_role_mode: DeveloperRoleMode) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer if developer_role_mode == DeveloperRoleMode::Preserve => "developer",
        Role::Developer => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::Function => "function",
    }
}

fn role_from_str(s: &str) -> Role {
    match s {
        "system" => Role::System,
        "user" => Role::User,
        "tool" => Role::Tool,
        _ => Role::Assistant,
    }
}

/// `model` defaults to empty for the same reason as on
/// [`OpenAiStreamChunk`]: the caller-facing body names the model the caller
/// addressed, so the upstream's echo is never needed to answer.
#[derive(Debug, Deserialize)]
pub struct OpenAiResponse {
    pub id: String,
    #[serde(default)]
    pub model: String,
    pub choices: Vec<OpenAiChoice>,
    #[serde(default)]
    pub usage: Option<OpenAiUsage>,
    /// The tier the upstream served the request on. Read as a raw value so
    /// a compatible server that puts something other than a string here
    /// cannot fail the whole response decode.
    #[serde(default)]
    pub service_tier: Option<serde_json::Value>,
}

/// The tier a top-level OpenAI-shape `service_tier` names, verbatim.
pub fn service_tier_of(raw: Option<&serde_json::Value>) -> Option<aibp_gateway::ServiceTier> {
    aibp_gateway::ServiceTier::openai(raw.and_then(|v| v.as_str()).map(str::to_owned))
}

#[derive(Debug, Deserialize)]
pub struct OpenAiChoice {
    #[serde(default)]
    pub index: Option<u32>,
    pub message: OpenAiResponseMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub logprobs: Option<serde_json::Value>,
}

/// A message `content`: OpenAI's string, or the array of content parts
/// some compatible servers answer with.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiResponseContent {
    Text(String),
    Parts(Vec<serde_json::Value>),
}

#[derive(Debug, Deserialize)]
pub struct OpenAiResponseMessage {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub content: Option<OpenAiResponseContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// DeepSeek-reasoner (and other reasoning models) return the
    /// chain-of-thought text at `message.reasoning_content` on the
    /// non-streaming path (#466). Without this field it was silently
    /// dropped at deserialization — the streaming path already
    /// surfaces it via `extract_reasoning_field`, but non-streaming
    /// had no capture. Forwarded to the client verbatim via
    /// `ChatMessage.extra` so OpenAI-SDK clients see
    /// `choices[0].message.reasoning_content`.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// OpenRouter (and some other OpenAI-compatible aggregators) put a
    /// reasoning model's chain-of-thought at `message.reasoning` —
    /// NOT the DeepSeek-canonical `message.reasoning_content` (#648).
    /// Captured here so `response_into_chat_response` can normalise it
    /// into the canonical `reasoning_content` slot; without this, an
    /// OpenRouter reasoning model that returns its whole answer as
    /// reasoning surfaces empty `content` AND empty `reasoning_content`
    /// to the customer. Default so non-OpenRouter upstreams (which omit
    /// the field) parse unaffected.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// gpt-4o-audio chat models return generated audio at `message.audio`
    /// (`{ id, data, transcript, expires_at }`) when the request asks for the
    /// audio output modality (`modalities:["text","audio"]` + `audio:{…}`).
    /// Without modeling it here the field is dropped at deserialize — the same
    /// closed-struct gap that dropped `reasoning_content`/`reasoning` (#684,
    /// cf #466/#648). Captured as a raw value (we don't model the sub-shape:
    /// `id`/`data`/`transcript`/`expires_at`) and surfaced verbatim to the
    /// client via `ChatMessage.extra`. Default so non-audio upstreams (which
    /// omit the field) parse unaffected.
    #[serde(default)]
    pub audio: Option<serde_json::Value>,
    /// Every other message field (`refusal`, `annotations`, the legacy
    /// `function_call`, …), relayed to the caller as sent.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

// `#[serde(default)]` at the container level so an upstream that omits
// any token counter (OpenAI-compatible providers vary on which fields
// they return) deserializes to 0 instead of failing the whole response
// body decode with `502 upstream_decode_error` (#474).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    /// Present on responses that touched the prompt cache. Subset of
    /// `prompt_tokens`. Optional so older API versions / non-cached
    /// responses parse without the field.
    #[serde(default)]
    pub prompt_tokens_details: Option<OpenAiPromptDetails>,
    /// Present on responses from o1 / o3 reasoning models. Subset of
    /// `completion_tokens`.
    #[serde(default)]
    pub completion_tokens_details: Option<OpenAiCompletionDetails>,
    /// DeepSeek-native context-cache HIT count (#542). DeepSeek's
    /// OpenAI-compatible response puts the cache counters at the top
    /// level of `usage` (not nested under `prompt_tokens_details` like
    /// OpenAI). Optional so OpenAI / other compat upstreams parse
    /// without it.
    #[serde(default)]
    pub prompt_cache_hit_tokens: Option<u32>,
    /// DeepSeek-native context-cache MISS count (#542).
    #[serde(default)]
    pub prompt_cache_miss_tokens: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
pub struct OpenAiPromptDetails {
    /// Tokens served from the prompt cache (50% of prompt rate).
    #[serde(default)]
    pub cached_tokens: Option<u32>,
    #[serde(default)]
    pub cache_write_tokens: Option<u32>,
    /// Audio / image input tokens, as reported (audio-input models).
    #[serde(default)]
    pub audio_tokens: Option<u32>,
    #[serde(default)]
    pub image_tokens: Option<u32>,
    #[serde(default)]
    pub text_tokens: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
pub struct OpenAiCompletionDetails {
    /// o1/o3 reasoning tokens. Same rate as `completion_tokens`,
    /// surfaced separately so admins can see "of which N were
    /// reasoning" on the dashboard.
    #[serde(default)]
    pub reasoning_tokens: Option<u32>,
    /// Audio / image output tokens, as reported (audio-output models).
    #[serde(default)]
    pub audio_tokens: Option<u32>,
    #[serde(default)]
    pub image_tokens: Option<u32>,
    #[serde(default)]
    pub text_tokens: Option<u32>,
    /// Predicted Outputs: prediction tokens that did / did not appear in
    /// the completion.
    #[serde(default)]
    pub accepted_prediction_tokens: Option<u32>,
    #[serde(default)]
    pub rejected_prediction_tokens: Option<u32>,
}

pub fn response_into_chat_response(raw: OpenAiResponse) -> ChatResponse {
    let mut choices = raw
        .choices
        .into_iter()
        .enumerate()
        .map(|(position, c)| choice_into_parts(position, c));
    let (message, finish, logprobs) = match choices.next() {
        Some((_, message, finish, logprobs)) => (message, finish, logprobs),
        None => (ChatMessage::assistant(""), FinishReason::Stop, None),
    };
    let more_choices = choices
        .map(
            |(index, message, finish_reason, logprobs)| aibp_gateway::chat::ChatChoice {
                index,
                message,
                finish_reason,
                logprobs,
            },
        )
        .collect();

    let usage = raw.usage.map(into_usage).unwrap_or_default();

    ChatResponse {
        id: raw.id,
        model: raw.model,
        message,
        finish_reason: finish,
        logprobs,
        more_choices,
        usage,
        service_tier: service_tier_of(raw.service_tier.as_ref()),
    }
}

fn choice_into_parts(
    position: usize,
    c: OpenAiChoice,
) -> (u32, ChatMessage, FinishReason, Option<serde_json::Value>) {
    let mut extra = c.message.extra;
    let has_tool_calls = c.message.tool_calls.as_ref().is_some_and(|t| !t.is_empty());
    if let Some(tool_calls) = c.message.tool_calls {
        if !tool_calls.is_empty() {
            extra.insert(
                "tool_calls".to_string(),
                serde_json::Value::Array(tool_calls),
            );
        }
    }
    // #466: surface DeepSeek-reasoner's reasoning_content on the
    // non-streaming path. Stashed in `extra` so render.rs's
    // RenderedMessage (which flattens `extra`) emits it as
    // `message.reasoning_content` on the wire — matching the
    // streaming path's `delta.reasoning_content`. Skip empty
    // strings so a model that returns `""` doesn't add a noise
    // field.
    //
    // #648: normalise OpenRouter's `message.reasoning` into the same
    // canonical `reasoning_content` slot. The DeepSeek-canonical
    // `reasoning_content` takes precedence when present; otherwise we
    // fall back to OpenRouter's `reasoning`.
    let reasoning_text = c
        .message
        .reasoning_content
        .filter(|s| !s.is_empty())
        .or(c.message.reasoning.filter(|s| !s.is_empty()));
    if let Some(reasoning) = reasoning_text {
        extra.insert(
            "reasoning_content".to_string(),
            serde_json::Value::String(reasoning),
        );
    }
    // #684: surface gpt-4o-audio's generated audio. A null/absent audio
    // adds no field.
    if let Some(audio) = c.message.audio {
        if !audio.is_null() {
            extra.insert("audio".to_string(), audio);
        }
    }
    // #395: carry the upstream `string | null` through verbatim. A
    // tool_calls response returns `content: null`; collapsing it to `""`
    // is a divergence. An array of content parts is kept as the parts.
    let (content, content_blocks) = match c.message.content {
        Some(OpenAiResponseContent::Text(text)) => (Some(text), None),
        Some(OpenAiResponseContent::Parts(parts)) => (None, Some(parts)),
        None => (None, None),
    };
    let message = ChatMessage {
        role: role_from_str(&c.message.role),
        content,
        content_blocks,
        name: None,
        tool_call_id: None,
        extra,
    };
    (
        c.index.unwrap_or(position as u32),
        message,
        turn_finish_reason(c.finish_reason.as_deref(), has_tool_calls),
        c.logprobs.filter(|l| !l.is_null()),
    )
}

pub fn into_usage(u: OpenAiUsage) -> UsageStats {
    let prompt = u.prompt_tokens_details.as_ref();
    let completion = u.completion_tokens_details.as_ref();
    UsageStats {
        prompt_tokens: u.prompt_tokens,
        completion_tokens: u.completion_tokens,
        total_tokens: u.total_tokens,
        // Normalize the cache-hit count into the canonical field for
        // ALL providers (#542): OpenAI nests it under
        // `prompt_tokens_details.cached_tokens`; DeepSeek puts it at the
        // top level as `prompt_cache_hit_tokens`. Prefer the OpenAI
        // nested form when present, else fall back to DeepSeek's native
        // field. This is what surfaces as `prompt_tokens_details.cached_tokens`
        // on the client response regardless of upstream.
        cached_prompt_tokens: prompt
            .and_then(|d| d.cached_tokens)
            // A *zeroed* nested detail must not mask a real native
            // count (PR #442 audit MEDIUM-1): a hybrid OpenAI-compat
            // proxy could send `prompt_tokens_details:{cached_tokens:0}`
            // alongside a non-zero top-level `prompt_cache_hit_tokens`.
            // Treat nested-zero as "no signal" so the native count
            // wins; a genuine nested non-zero still takes precedence.
            .filter(|&n| n > 0)
            .or(u.prompt_cache_hit_tokens)
            .unwrap_or(0),
        cache_write_tokens: prompt.and_then(|d| d.cache_write_tokens),
        reasoning_tokens: completion.and_then(|d| d.reasoning_tokens).unwrap_or(0),
        // OpenAI doesn't currently expose Anthropic-style cache
        // creation/read counters; leave at 0 (cp-api falls back to
        // prompt rate for unset cache counters).
        cache_creation_tokens: 0,
        cache_creation_ttl: aibp_gateway::CacheCreationTtl::NONE,
        cache_read_tokens: 0,
        // Preserve DeepSeek's native counters verbatim for passthrough
        // (#542) so a client reading the native field names still works,
        // alongside the normalized `cached_prompt_tokens` above. `None`
        // for non-DeepSeek upstreams → the renderer omits the fields.
        prompt_cache_hit_tokens: u.prompt_cache_hit_tokens,
        prompt_cache_miss_tokens: u.prompt_cache_miss_tokens,
        modality: aibp_gateway::ModalityTokens {
            prompt_audio_tokens: prompt.and_then(|d| d.audio_tokens),
            prompt_image_tokens: prompt.and_then(|d| d.image_tokens),
            completion_audio_tokens: completion.and_then(|d| d.audio_tokens),
            completion_image_tokens: completion.and_then(|d| d.image_tokens),
        },
        openai_details: aibp_gateway::OpenAiUsageDetails {
            cached_tokens_reported: prompt.is_some_and(|d| d.cached_tokens.is_some()),
            reasoning_tokens_reported: completion.is_some_and(|d| d.reasoning_tokens.is_some()),
            prompt_text_tokens: prompt.and_then(|d| d.text_tokens),
            completion_text_tokens: completion.and_then(|d| d.text_tokens),
            accepted_prediction_tokens: completion.and_then(|d| d.accepted_prediction_tokens),
            rejected_prediction_tokens: completion.and_then(|d| d.rejected_prediction_tokens),
        },
        // `total_tokens` decodes to 0 when the upstream omits it, which is
        // exactly "not reported".
        upstream_total_tokens: u.total_tokens,
        reasoning_folded_into_completion: 0,
    }
}

/// The finish reason of a turn that may have called tools. Some
/// OpenAI-compatible upstreams (Gemini's) end a tool-calling turn with the
/// generic `stop`; a client that runs tools on `tool_calls` (or on the
/// `tool_use` it maps to) would stop there instead. Any other terminal
/// reason is kept, since it says something `tool_calls` would hide.
fn turn_finish_reason(raw: Option<&str>, called_tools: bool) -> FinishReason {
    match finish_reason(raw) {
        FinishReason::Stop if called_tools => FinishReason::ToolCalls,
        other => other,
    }
}

fn finish_reason(raw: Option<&str>) -> FinishReason {
    match raw {
        Some("stop") | None => FinishReason::Stop,
        Some("length") => FinishReason::Length,
        Some("content_filter") => FinishReason::ContentFilter,
        Some("tool_calls") => FinishReason::ToolCalls,
        Some(other) => FinishReason::Other(other.to_string()),
    }
}

/// `model` defaults to empty: OpenAI-compatible servers and proxies in
/// front of them do not all repeat it on every chunk, and nothing
/// downstream needs it (the caller-facing body names the model the caller
/// addressed; an empty value only leaves the recorded provider model
/// version unset).
#[derive(Debug, Deserialize)]
#[serde(try_from = "RawStreamChunk")]
pub struct OpenAiStreamChunk {
    pub id: String,
    pub model: String,
    /// `None` when the key is absent: OpenAI sends such a chunk on
    /// audio-output streams, between the finish and the usage chunk.
    pub choices: Option<Vec<OpenAiStreamChoice>>,
    pub usage: Option<OpenAiUsage>,
    /// See [`OpenAiResponse::service_tier`].
    pub service_tier: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct RawStreamChunk {
    id: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    choices: Option<Vec<OpenAiStreamChoice>>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
    #[serde(default)]
    service_tier: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<serde_json::Value>,
}

impl TryFrom<RawStreamChunk> for OpenAiStreamChunk {
    type Error = &'static str;

    /// A frame whose `error` reports a failure is the provider reporting it
    /// inside the stream, not a chunk — with or without `choices` (OpenRouter
    /// sends `"choices": []` beside it): it fails to parse, so the caller's
    /// in-band error capture takes it.
    fn try_from(raw: RawStreamChunk) -> Result<Self, Self::Error> {
        if raw
            .error
            .as_ref()
            .is_some_and(aibp_gateway::in_band_error_reported)
        {
            return Err("an in-band error frame, not a chunk");
        }
        Ok(Self {
            id: raw.id,
            model: raw.model,
            choices: raw.choices,
            usage: raw.usage,
            service_tier: raw.service_tier,
        })
    }
}

#[derive(Debug, Deserialize)]
pub struct OpenAiStreamChoice {
    #[serde(default)]
    pub index: Option<u32>,
    #[serde(default)]
    pub delta: OpenAiStreamDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub logprobs: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
pub struct OpenAiStreamDelta {
    #[serde(default)]
    pub role: Option<String>,
    /// A string, or (from some compatible servers) an array of content
    /// parts, whose text and reasoning parts are relayed.
    #[serde(default)]
    pub content: Option<OpenAiResponseContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// Canonical reasoning slot — DeepSeek emits this directly; for
    /// upstreams that put their reasoning text at a different path
    /// (issue #302 §5 `response.reasoning_field`) the bridge runs
    /// [`extract_reasoning_field`](crate::overrides::extract_reasoning_field)
    /// over the parsed [`Value`] before the typed parse so the lifted
    /// string lands here.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// OpenRouter (and some OpenAI-compatible aggregators) stream the
    /// chain-of-thought at `delta.reasoning` — NOT the DeepSeek-canonical
    /// `delta.reasoning_content` (#502, streaming parity with the
    /// non-stream #648 fix). Normalised into the canonical
    /// `reasoning_content` slot in [`stream_chunk_into_chat_chunks`] with no
    /// per-key config required. Default so non-OpenRouter upstreams (which
    /// omit the field) parse unaffected.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Audio output models stream `delta.audio` (`id`, `transcript`,
    /// `data`, and a final `expires_at`); relayed as sent.
    #[serde(default)]
    pub audio: Option<serde_json::Value>,
    /// Every other delta field (`refusal`, the legacy `function_call`,
    /// `annotations`, …), relayed as sent.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Supplies the `index` a streamed tool-call delta omits.
///
/// Every consumer groups streamed tool-call fragments by `index`, but
/// Gemini's OpenAI-compatible endpoints (AI Studio and Vertex) send each
/// call whole in its own chunk with no `index` at all, so two parallel calls
/// would land on the same slot and have their arguments concatenated. A
/// delta without `index` that names a new call `id` opens the next slot; one
/// without an `id`, or repeating the current one, continues the current slot.
/// One indexer lives for exactly one upstream stream.
///
/// Each choice of a multi-choice stream numbers its calls on its own.
#[derive(Debug, Default)]
pub struct ToolCallIndexer {
    choices: std::collections::BTreeMap<u32, ChoiceToolCallIndexer>,
}

impl ToolCallIndexer {
    fn choice(&mut self, index: u32) -> &mut ChoiceToolCallIndexer {
        self.choices.entry(index).or_default()
    }
}

#[derive(Debug, Default)]
struct ChoiceToolCallIndexer {
    next: u64,
    current: Option<(u64, Option<String>)>,
}

impl ChoiceToolCallIndexer {
    fn saw_tool_call(&self) -> bool {
        self.current.is_some()
    }

    fn fill(&mut self, tool_calls: &mut [serde_json::Value]) {
        for call in tool_calls {
            let Some(call) = call.as_object_mut() else {
                continue;
            };
            let id = call
                .get("id")
                .and_then(serde_json::Value::as_str)
                .filter(|id| !id.is_empty());
            let explicit = call.get("index").and_then(serde_json::Value::as_u64);
            let index = explicit.unwrap_or(match (&self.current, id) {
                (Some((current, _)), None) => *current,
                (Some((current, Some(current_id))), Some(id)) if current_id == id => *current,
                _ => self.next,
            });
            match &mut self.current {
                Some((current, current_id)) if *current == index => {
                    if let Some(id) = id.filter(|id| current_id.as_deref() != Some(*id)) {
                        *current_id = Some(id.to_owned());
                    }
                }
                _ => self.current = Some((index, id.map(str::to_owned))),
            }
            self.next = self.next.max(index + 1);
            if explicit.is_none() {
                call.insert("index".into(), index.into());
            }
        }
    }
}

/// The text and reasoning of one streamed choice, as the chunks that carry
/// them in order: each chunk holds an optional reasoning run followed by an
/// optional text run, which every renderer writes in that order.
///
/// A `reasoning_content` (or `reasoning`) field wins over reasoning parts,
/// as it does on a non-streamed answer (`ChatMessage::reasoning_text`),
/// and leads the text. Reasoning parts are read through
/// [`aibp_gateway::chat::reasoning_part_text`]; a part-array delta with
/// neither text nor reasoning keeps relaying an empty `content`.
fn delta_runs(
    reasoning_field: Option<String>,
    content: Option<OpenAiResponseContent>,
