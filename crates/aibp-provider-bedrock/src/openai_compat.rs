//! Bedrock Runtime's OpenAI-compatible Chat Completions endpoint
//! (`POST /openai/v1/chat/completions` on the bedrock-runtime host).
//!
//! AWS serves Grok and OpenAI GPT 5.6 and newer here, and the request keeps
//! its OpenAI shape instead of being rewritten to Converse. A request that
//! needs something only Converse offers — a Bedrock-native block, a
//! `json_schema` format without its schema, or tools on a GPT model while it
//! reasons — is still served by Converse ([`needs_converse`]).
//!
//! The endpoint authenticates with the provider key's AWS credentials,
//! signed with SigV4 for the `bedrock` service.

use std::borrow::Cow;
use std::time::{Duration, Instant};

use aibp_gateway::content_part::{parse_part, ContentPart, MediaSource};
use aibp_gateway::media_fetch::{fetch_media_urls, Encoding};
use aibp_gateway::{
    BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatFormat, ChatResponse, Role,
    SseDecoder, SseEvent,
};
use aibp_provider_openai::wire::{
    build_request, messages_from, response_into_chat_response, stream_chunk_into_chat_chunks,
    DeveloperRoleMode, OpenAiResponse, OpenAiStreamChunk, ToolCallIndexer,
};
use futures::StreamExt;
use serde_json::Value;

use crate::bridge::{
    auth_headers, capability_id, is_arn, strip_region_prefix, BedrockSecret, RequestAuth,
};

const CHAT_COMPLETIONS_PATH: &str = "/openai/v1/chat/completions";

/// The `openai.gpt-<major>[.<minor>]` version a model id names, or `None`
/// for anything else — gpt-oss included, whose name has no version.
fn gpt_version(model_id: &str) -> Option<(u32, u32)> {
    let bytes = model_id.as_bytes();
    let needle = "openai.gpt-";
    let mut from = 0;
    while let Some(found) = model_id[from..].find(needle) {
        let at = from + found;
        from = at + needle.len();
        if at > 0 && !matches!(bytes[at - 1], b'.' | b'/') {
            continue;
        }
        let rest = &model_id[from..];
        let major_len = rest.bytes().take_while(u8::is_ascii_digit).count();
        if major_len == 0 || major_len > 3 {
            continue;
        }
        let major: u32 = rest[..major_len].parse().ok()?;
        let after = &rest[major_len..];
        let minor = after
            .strip_prefix('.')
            .map(|m| {
                let len = m.bytes().take_while(u8::is_ascii_digit).count();
                (len > 0 && len <= 3)
                    .then(|| m[..len].parse::<u32>().ok())
                    .flatten()
            })
            .unwrap_or(Some(0));
        return Some((major, minor.unwrap_or(0)));
    }
    None
}

fn is_grok(model_id: &str) -> bool {
    let bytes = model_id.as_bytes();
    model_id
        .match_indices("xai.grok-")
        .any(|(at, _)| at == 0 || matches!(bytes[at - 1], b'.' | b'/'))
}

/// A GPT-5.x or GPT-6.x model id, never gpt-oss.
pub(crate) fn is_openai_gpt(model_id: &str) -> bool {
    gpt_version(model_id).is_some()
}

/// Grok, and GPT 5.6 and newer: the families AWS serves on the Chat
/// Completions endpoint.
fn chat_completions_family(model_id: &str) -> bool {
    is_grok(model_id) || gpt_version(model_id).is_some_and(|v| v >= (5, 6))
}

/// Whether a model is served by the Chat Completions endpoint by default:
/// a family above, addressed through a cross-region inference profile
/// (`global.`, `us.`, `us-gov.`, …). An in-region id and an ARN stay on
/// Converse.
pub(crate) fn is_default_route(model_id: &str) -> bool {
    !is_arn(model_id)
        && strip_region_prefix(model_id) != model_id
        && chat_completions_family(model_id)
}

/// Bedrock-native request fields only Converse forwards.
const CONVERSE_ONLY_FIELDS: &[&str] = &[
    "guardrailConfig",
    "performanceConfig",
    "serviceTier",
    "requestMetadata",
    "outputConfig",
    "additionalModelRequestFields",
    "additionalModelResponseFieldPaths",
    "promptVariables",
];

/// Whether a request on a Chat Completions model must still go to Converse.
pub(crate) fn needs_converse(req: &ChatFormat, model_id: &str) -> bool {
    if CONVERSE_ONLY_FIELDS
        .iter()
        .any(|k| req.extra.get(*k).is_some_and(|v| !v.is_null()))
    {
        return true;
    }
    // A `json_schema` format without its schema object stays on Converse.
    if let Some(Value::Object(rf)) = req.extra.get("response_format") {
        if rf.get("type").and_then(Value::as_str) == Some("json_schema")
            && !rf.contains_key("json_schema")
        {
            return true;
        }
    }
    let has_tools = ["tools", "functions"].iter().any(|k| {
        req.extra
            .get(*k)
            .is_some_and(|v| v.as_array().is_some_and(|a| !a.is_empty()))
    });
    // GPT takes function tools here only while it does not reason, which is
    // every effort but "none" and the default; Converse serves tools at any
    // effort. Grok takes them here with any effort.
    has_tools
        && !is_grok(model_id)
        && req.extra.get("reasoning_effort").and_then(Value::as_str) != Some("none")
}

/// Whether this request is served by the Chat Completions endpoint.
pub(crate) fn serves(req: &ChatFormat, model_id: &str) -> bool {
    is_default_route(model_id) && !needs_converse(req, model_id)
}

/// Shape the OpenAI body for this endpoint. Every parameter goes out as
/// the caller sent it, including ones AWS refuses for the model, so the
/// caller gets AWS's own error; only `max_tokens` is sent as
/// `max_completion_tokens`, which every model here accepts and GPT 5.6
