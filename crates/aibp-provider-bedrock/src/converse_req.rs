//! The parts of a Converse request built from a chat request's top-level
//! fields: `additionalModelRequestFields`, the Bedrock-native request blocks
//! (`guardrailConfig`, `performanceConfig`, `serviceTier`,
//! `requestMetadata`, `outputConfig`), and the per-publisher translation of
//! `reasoning_effort`, `stop`, `max_completion_tokens`, `top_k` and
//! `parallel_tool_calls`.
//!
//! References:
//! - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html>
//! - <https://docs.aws.amazon.com/bedrock/latest/userguide/inference-reasoning.html>

use aibp_gateway::{BridgeError, ChatFormat};
use aws_sdk_bedrockruntime::types::{
    GuardrailConfiguration, GuardrailStreamConfiguration, GuardrailStreamProcessingMode,
    GuardrailTrace, JsonSchemaDefinition, OutputConfig, OutputFormat, OutputFormatStructure,
    OutputFormatType, PerformanceConfigLatency, PerformanceConfiguration, PromptVariableValues,
    ServiceTier, ServiceTierType,
};
use serde_json::{Map, Value};

use crate::bridge::{capability_id, strip_region_prefix};
use crate::openai_compat::is_openai_gpt;

/// OpenAI Chat Completions parameters with no Converse field of their
/// own. A publisher whose Converse contract defines one takes it as an
/// `additionalModelRequestFields` member ([`passes_through`]); every
/// other publisher has no place for it.
const OPENAI_UNTRANSLATED: &[&str] = &[
    "audio",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "metadata",
    "modalities",
    "n",
    "parallel_tool_calls",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "prompt_cache_retention",
    "response_format",
    "safety_identifier",
    "seed",
    "store",
    "top_logprobs",
    "user",
    "verbosity",
    "web_search_options",
];

/// Top-level request fields that are never forwarded as
/// `additionalModelRequestFields`: the OpenAI parameters Converse carries in
/// its own fields or the gateway translates, the fields the gateway
/// consumes itself, and the Bedrock-native blocks that have their own place
/// in the request.
const TRANSLATED: &[&str] = &[
    // OpenAI Chat Completions, carried by Converse's own fields
    "function_call",
    "functions",
    "max_completion_tokens",
    "max_tokens",
    "messages",
    "model",
    "reasoning_effort",
    "service_tier",
    "stop",
    "stream",
    "stream_options",
    "temperature",
    "tool_choice",
    "tools",
    "top_p",
    // Translated or consumed by the gateway
    "thinking",
    "output_config",
    "anthropic_beta",
    "context_management",
    "cache_control",
    "top_k",
    "extra_body",
    "extra_headers",
    "model_id",
    // Bedrock-native request blocks and top-level Converse fields
    "additionalModelRequestFields",
    "additionalModelResponseFieldPaths",
    "promptVariables",
    "guardrailConfig",
    "performanceConfig",
    "serviceTier",
    "requestMetadata",
    "outputConfig",
];

/// The OpenAI models on Converse: gpt-oss, GPT and Grok. AWS's OpenAI
/// model page: "Include any other fields in the
/// `additionalModelRequestFields` object."
fn is_openai_family(id: &str) -> bool {
    id.contains("gpt-oss") || is_openai_gpt(id) || id.starts_with("xai.grok-")
}

/// Whether an untranslated OpenAI parameter reaches this model as an
/// `additionalModelRequestFields` member, per its publisher's Bedrock
/// request body. `n`, `logprobs` and `top_logprobs` never do: Converse
/// answers with one message and no log probabilities, so what they ask
/// for would be billed and lost. A `json_schema` `response_format` becomes
/// the request's tool or output config instead.
fn passes_through(key: &str, req: &ChatFormat, id: &str) -> bool {
    if is_openai_family(id) {
        return match key {
            "n" | "logprobs" | "top_logprobs" => false,
            "response_format" => {
                req.extra
                    .get("response_format")
                    .and_then(|rf| rf.get("type"))
                    .and_then(Value::as_str)
                    != Some("json_schema")
            }
            _ => true,
        };
    }
    // Cohere Command R / R+: `seed`, `frequency_penalty`, `presence_penalty`.
    if id.starts_with("cohere.command-r") {
        return matches!(key, "seed" | "frequency_penalty" | "presence_penalty");
    }
    // AI21 Jamba: `frequency_penalty`, `presence_penalty`.
    if id.starts_with("ai21.jamba") {
        return matches!(key, "frequency_penalty" | "presence_penalty");
    }
    false
}

/// The caller's own `additionalModelRequestFields`: the object they sent
/// under that name, merged with every top-level field that is not an
/// OpenAI parameter or one the gateway handles, and with the OpenAI
/// parameters this model's Converse contract takes there.
pub(crate) fn caller_additional_fields(req: &ChatFormat, model_id: &str) -> Map<String, Value> {
    let id = base_id(model_id);
    let mut fields = match req.extra.get("additionalModelRequestFields") {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    for (key, value) in &req.extra {
        let key = key.as_str();
        let forward = if TRANSLATED.contains(&key) {
            false
        } else if OPENAI_UNTRANSLATED.contains(&key) {
            passes_through(key, req, &id)
        } else {
            true
        };
        if forward {
            fields.insert(key.to_string(), value.clone());
        }
    }
    fields
}

/// `additionalModelResponseFieldPaths`: the JSON pointers into the model's
/// response that Converse returns as `additionalModelResponseFields`.
fn additional_response_field_paths(req: &ChatFormat) -> Result<Option<Vec<String>>, BridgeError> {
    const WANT: &str = "must be an array of strings";
    match req.extra.get("additionalModelResponseFieldPaths") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .map(Some)
            .ok_or_else(|| invalid("additionalModelResponseFieldPaths", WANT)),
        Some(_) => Err(invalid("additionalModelResponseFieldPaths", WANT)),
    }
}

/// `promptVariables`: the values for a Prompt management prompt's
/// variables, each `{"text": "..."}`.
fn prompt_variables(req: &ChatFormat) -> Result<Vec<(String, PromptVariableValues)>, BridgeError> {
    const WANT: &str = "values must be {\"text\": string} objects";
