//! An Anthropic Messages body sent to Claude on a cloud platform's own
//! Messages routes — Amazon Bedrock `InvokeModel` and Vertex AI
//! `rawPredict` — instead of being translated through the chat form.
//!
//! Both platforms take the Anthropic Messages body with a few differences,
//! which [`shape_request`] applies and nothing else:
//!
//! - the model is named by the URL, so `model` leaves the body, and the
//!   platform's own `anthropic_version` goes in;
//! - a closed set of top-level fields is accepted ([`allowed_fields`]),
//!   and `metadata` carries `user_id` only;
//! - `anthropic-beta` values are the ones the platform knows
//!   ([`platform_beta`]), mapped to its own names where they differ —
//!   Bedrock reads them from the body's `anthropic_beta`, Vertex AI from
//!   the header;
//! - a `cache_control` marker loses the sub-fields the platform refuses;
//! - neither platform reads media from a URL, so the gateway downloads it
//!   ([`media_urls`] / [`inline_media`]).
//!
//! Reference:
//! <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-request-response.html>,
//! <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude>.

use std::collections::BTreeSet;

use aibp_gateway::media_fetch::{FetchedMedia, MediaUrl};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Bedrock,
    Vertex,
}

impl Platform {
    /// The upstream's name in a client-facing message.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Bedrock => "Claude on Amazon Bedrock",
            Self::Vertex => "Claude on Vertex AI",
        }
    }

    fn anthropic_version(self) -> &'static str {
        match self {
            Self::Bedrock => "bedrock-2023-05-31",
            Self::Vertex => "vertex-2023-10-16",
        }
    }
}

/// The top-level request fields Bedrock `InvokeModel` accepts for Claude.
const BEDROCK_FIELDS: &[&str] = &[
    "anthropic_version",
    "anthropic_beta",
    "max_tokens",
    "messages",
    "system",
    "stop_sequences",
    "temperature",
    "top_p",
    "top_k",
    "tools",
    "tool_choice",
    "thinking",
    "metadata",
    "output_config",
    "safeguards",
    "context_management",
];

/// The top-level request fields forwarded to Vertex AI `rawPredict`: the
/// Anthropic Messages request fields, without `service_tier`, which
/// Vertex AI refuses.
const VERTEX_FIELDS: &[&str] = &[
    "anthropic_version",
    "max_tokens",
    "messages",
    "metadata",
    "stop_sequences",
    "stream",
    "system",
    "temperature",
    "thinking",
    "tool_choice",
    "tools",
    "top_k",
    "top_p",
    "inference_geo",
    "mcp_servers",
    "context_management",
    "compaction",
    "container",
    "output_config",
    "speed",
    "cache_control",
    "safeguards",
];

pub fn allowed_fields(platform: Platform) -> &'static [&'static str] {
    match platform {
        Platform::Bedrock => BEDROCK_FIELDS,
        Platform::Vertex => VERTEX_FIELDS,
    }
}

/// `anthropic-beta` values Bedrock accepts, keyed by the Anthropic name.
/// A value not listed is dropped: Bedrock answers an unknown one with 400
/// ("invalid beta flag"). Measured against Claude Sonnet 4.5 `InvokeModel`.
const BEDROCK_BETAS: &[(&str, &str)] = &[
    (
        "advanced-tool-use-2025-11-20",
        "tool-search-tool-2025-10-19",
    ),
    ("claude-code-20250219", "claude-code-20250219"),
    ("compact-2026-01-12", "compact-2026-01-12"),
    ("computer-use-2025-01-24", "computer-use-2025-01-24"),
    ("computer-use-2025-11-24", "computer-use-2025-11-24"),
    ("context-1m-2025-08-07", "context-1m-2025-08-07"),
    (
        "context-management-2025-06-27",
        "context-management-2025-06-27",
    ),
    (
        "dev-full-thinking-2025-05-14",
        "dev-full-thinking-2025-05-14",
    ),
    ("effort-2025-11-24", "effort-2025-11-24"),
    (
        "fine-grained-tool-streaming-2025-05-14",
        "fine-grained-tool-streaming-2025-05-14",
    ),
    (
        "interleaved-thinking-2025-05-14",
        "interleaved-thinking-2025-05-14",
    ),
    (
        "mid-conversation-output-config-2026-07-01",
        "mid-conversation-output-config-2026-07-01",
    ),
    (
        "mid-conversation-tool-changes-2026-07-01",
        "mid-conversation-tool-changes-2026-07-01",
    ),
    ("output-128k-2025-02-19", "output-128k-2025-02-19"),
    (
        "structured-outputs-2025-11-13",
        "structured-outputs-2025-11-13",
    ),
    (
        "thinking-token-count-2026-05-13",
        "thinking-token-count-2026-05-13",
    ),
    (
        "token-efficient-tools-2025-02-19",
        "token-efficient-tools-2025-02-19",
    ),
    ("tool-examples-2025-10-29", "tool-examples-2025-10-29"),
    ("tool-search-tool-2025-10-19", "tool-search-tool-2025-10-19"),
];

/// `anthropic-beta` values Vertex AI accepts, keyed by the Anthropic name.
const VERTEX_BETAS: &[(&str, &str)] = &[
    (
        "advanced-tool-use-2025-11-20",
        "tool-search-tool-2025-10-19",
    ),
    ("compact-2026-01-12", "compact-2026-01-12"),
    ("computer-use-2025-01-24", "computer-use-2025-01-24"),
    ("computer-use-2025-11-24", "computer-use-2025-11-24"),
    ("context-1m-2025-08-07", "context-1m-2025-08-07"),
    (
        "context-management-2025-06-27",
        "context-management-2025-06-27",
    ),
    (
        "dangerous-tool-use-2026-09-03",
        "dangerous-tool-use-2026-09-03",
    ),
    (
        "interleaved-thinking-2025-05-14",
        "interleaved-thinking-2025-05-14",
    ),
    ("per-turn-control-2026-07-01", "per-turn-control-2026-07-01"),
    (
        "thinking-binding-controls-2026-08-01",
        "thinking-binding-controls-2026-08-01",
    ),
    (
        "thinking-display-updates-2026-08-18",
        "thinking-display-updates-2026-08-18",
    ),
    ("tool-search-tool-2025-10-19", "tool-search-tool-2025-10-19"),
    ("web-search-2025-03-05", "web-search-2025-03-05"),
    ("inline-tools-2026-09-15", "inline-tools-2026-09-15"),
];

/// The platform's name for an Anthropic `anthropic-beta` value, `None`
/// when the platform does not take it.
pub fn platform_beta(platform: Platform, beta: &str) -> Option<&'static str> {
    let table = match platform {
        Platform::Bedrock => BEDROCK_BETAS,
        Platform::Vertex => VERTEX_BETAS,
    };
    table.iter().find(|(k, _)| *k == beta).map(|(_, v)| *v)
}

const EFFORT_BETA: &str = "effort-2025-11-24";
const COMPACT_BETA: &str = "compact-2026-01-12";
const CONTEXT_MANAGEMENT_BETA: &str = "context-management-2025-06-27";
const TOOL_SEARCH_BETA: &str = "tool-search-tool-2025-10-19";
const WEB_SEARCH_BETA: &str = "web-search-2025-03-05";
const DANGEROUS_TOOL_USE_BETA: &str = "dangerous-tool-use-2026-09-03";
const PER_TURN_CONTROL_BETA: &str = "per-turn-control-2026-07-01";

/// The `context_management.edits` types Bedrock `InvokeModel` runs, with
/// the beta each needs. Any other edit is refused there with a 400.
const BEDROCK_CONTEXT_EDITS: &[(&str, &str)] = &[
    ("compact_20260112", COMPACT_BETA),
    ("clear_tool_uses_20250919", CONTEXT_MANAGEMENT_BETA),
];

/// The values of every `anthropic-beta` header in `headers`, comma lists
/// split.
pub fn header_betas(headers: Option<&http::HeaderMap>) -> Vec<String> {
    headers
        .into_iter()
        .flat_map(|h| h.get_all("anthropic-beta"))
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .collect()
}

/// The Claude model name inside a platform model id —
/// `claude-sonnet-4-5-20250929-v1:0` out of
/// `us.anthropic.claude-sonnet-4-5-20250929-v1:0` or an inference-profile
/// ARN ending in one, `claude-sonnet-4-5@20250929` as it is.
pub fn claude_name(upstream_id: &str) -> &str {
    let tail = upstream_id.rsplit('/').next().unwrap_or(upstream_id);
    match tail.to_ascii_lowercase().find("claude") {
        Some(at) => &tail[at..],
        None => tail,
    }
}

/// Adapt a caller's Anthropic Messages body for `platform` in place and
/// return the `anthropic-beta` values to send: on Bedrock they are also
/// written into the body, on Vertex AI the caller sends them as the
/// header. `betas` are the request's own (`anthropic-beta` headers).
pub fn shape_request(
    body: &mut Value,
    platform: Platform,
    upstream_id: &str,
    betas: Vec<String>,
) -> Vec<String> {
    let Some(obj) = body.as_object_mut() else {
        return Vec::new();
    };
    obj.remove("model");
    if platform == Platform::Bedrock {
        obj.remove("stream");
    }
    obj.insert(
        "anthropic_version".to_string(),
        Value::String(platform.anthropic_version().to_string()),
    );
    if let Some(metadata) = obj.remove("metadata") {
        let mut kept = Map::new();
        if let Some(user_id) = metadata.get("user_id").filter(|v| v.is_string()) {
            kept.insert("user_id".to_string(), user_id.clone());
