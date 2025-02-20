//! Render the gateway's normalised `ChatResponse` / `ChatChunk` into the
//! OpenAI wire shape that clients expect on `/v1/chat/completions`.
//!
//! The structure is intentionally independent from the provider crates'
//! upstream types — those describe what we *received*, while these
//! describe what we *emit*. Keeping them separate means a client-facing
//! schema change doesn't ripple into every provider adapter.
//!
//! ## `model` field contract (AIBP-Cloud#410)
//!
//! `response.model` is always the **customer-facing model name** the
//! caller put on the request — for a direct model that's the model's
//! display name; for a routing group that's the group name. It is
//! never the upstream provider's raw id (e.g. `gpt-4o`) and never the
//! routing target's display name. This keeps two contracts stable:
//!
//! 1. **Symmetric with direct models.** A request to `failover-group-X`
//!    sees `model: "failover-group-X"` back, exactly the same shape as
//!    a request to a direct model already produced before this PR.
//! 2. **Failover-stable and provider-agnostic.** Customer dashboards
//!    keyed on `response.model` don't flap when a target rotates out,
//!    and a cross-provider routing group never leaks `gpt-4o` vs
//!    `claude-3-5-sonnet` into the client's vocabulary.
//!
//! When the caller wants to know *which* target actually served the
//! request (cost attribution, "did my failover fire?", A/B analysis),
//! the proxy emits an `x-aibp-served-by` response header carrying
//! the winning target's display name, when `proxy.expose_debug_headers`
//! is enabled. See `chat::chat_completions`.

use aibp_gateway::{ChatChunk, ChatResponse, FinishReason, Role};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ChatCompletion {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<NonStreamChoice>,
    pub usage: Usage,
    /// The upstream's own `service_tier`, passed through only from an
    /// OpenAI-shape upstream and omitted when it sent none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct NonStreamChoice {
    pub index: u32,
    pub message: RenderedMessage,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct RenderedMessage {
    pub role: &'static str,
    /// `Option<String>` — NOT `#[serde(skip_serializing_if)]`. OpenAI
    /// emits an explicit `"content": null` on a `tool_calls` response
    /// (the assistant chose to call a tool, there is no text reply), so
    /// `None` MUST serialize as JSON `null`, not be omitted (#395).
    /// Contrast the streaming `RenderedDelta.content`, which correctly
    /// uses `skip_serializing_if` because OpenAI omits `delta.content`
    /// on tool-call chunks. An upstream that answered with an array of
    /// content parts has them relayed as the array.
    pub content: Option<RenderedContent>,
    /// Forward-compatible bag for OpenAI message-level fields the
    /// gateway doesn't model directly on `ChatMessage` (e.g.
    /// `tool_calls` for cross-provider tool-use translation,
    /// `refusal` for OpenAI's safety-classifier output, `audio` for
    /// realtime/4o audio models). Bridges populate this on the way
    /// back from the upstream; serde flatten emits each entry as a
    /// top-level field on the wire so OpenAI SDK clients see the
    /// standard shape.
    #[serde(flatten, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum RenderedContent {
    Text(String),
    Parts(Vec<serde_json::Value>),
}

impl RenderedMessage {
    fn from_message(message: aibp_gateway::ChatMessage) -> Self {
        let content = match (message.content, message.content_blocks) {
            (Some(text), _) => Some(RenderedContent::Text(text)),
            (None, Some(parts)) => Some(RenderedContent::Parts(parts)),
            (None, None) => None,
        };
        Self {
            role: role_to_str(message.role),
            content,
            // Forward bridge-populated fields (`tool_calls`, `refusal`,
            // `annotations`, `audio`, …) through to the caller.
            extra: message.extra,
        }
    }
}

#[derive(Debug, Serialize, Default)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    /// OpenAI-canonical prompt-token breakdown. Each counter is emitted
    /// when the upstream reported it — a reported `0` included, so an
    /// OpenAI-shape upstream's details reach the caller as it sent them —
    /// and the whole object is omitted when nothing was reported, so
    /// callers that branch on the field's presence behave like they do
    /// against api.openai.com. Bridged upstreams fill it through their
    /// existing mappings (`cached_tokens` from an Anthropic / Bedrock
    /// cache read or DeepSeek's native hit count, `cache_creation_tokens`
    /// from a cache write); nothing is invented for one that reports none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// OpenAI-canonical completion-token breakdown, under the same rule.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// DeepSeek-native cache-hit counter, passed through verbatim
    /// (#542/#465) alongside the normalized `prompt_tokens_details`
    /// above so DeepSeek-aware clients reading the native field name
    /// still work. Omitted for upstreams that don't emit it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_hit_tokens: Option<u32>,
    /// DeepSeek-native cache-miss counter, passed through verbatim
    /// (#542/#465).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_miss_tokens: Option<u32>,
}

#[derive(Debug, Serialize, Default)]
pub struct PromptTokensDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_tokens: Option<u32>,
    /// Raw OpenAI cache-write counter, kept separate from additive cache creation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,
    /// Cache creation reported by an Anthropic-shape upstream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_tokens: Option<u32>,
