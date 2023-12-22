//! Per-`ProviderKey` request/response override primitives.
//!
//! Skeleton for [api7/AIBP-Cloud#302](https://github.com/api7/AIBP-Cloud/issues/302)
//! Phase A. The issue's §5 RuntimeConfig adds a `request` block
//! (`param_renames` / `param_constraints` / `default_headers` /
//! `default_body_fields`) and a `response` block (`stream_done_marker` /
//! `content_list_to_string` / `error_envelope` / `reasoning_field`) so
//! cp-api can capture per-provider quirks without forking a Bridge.
//!
//! This module ships the primitive transforms. **Nothing in
//! [`OpenAiBridge`](crate::OpenAiBridge) wires them in yet** — Phase
//! A2.5 added the on-disk shape (`RequestOverrides` / `ResponseOverrides`
//! on [`aibp_core::ProviderKey`]); Phase D consumes the functions
//! here from inside the Bridge once the new contract cuts over. Until
//! then the public API is exercised by unit tests against
//! `serde_json::Value` / `http::HeaderMap` inputs.
//!
//! The closed schema types ([`ParamConstraints`], [`StreamDoneMarker`])
//! live in `aibp-core` so cp-api can write them straight into etcd
//! payloads; this module re-uses those types for its apply-function
//! signatures so cp-api and the DP agree on a single wire shape.
//! [`StreamDoneOutcome`] is purely a runtime evaluation result and
//! stays here — it never serializes.
//!
//! Reference implementations consulted:
//! - Established OpenAI-compatible gateways' content-block flattening
//!   (`convert_content_list_to_str`-style) and the request-side
//!   string-content config flag they expose.
//! - DeepSeek reasoning shape (`delta.reasoning_content`) —
//!   <https://api-docs.deepseek.com/guides/reasoning_model>
//! - OpenAI SSE `data: [DONE]` terminator —
//!   <https://platform.openai.com/docs/api-reference/chat/streaming>

use std::collections::HashMap;

use aibp_core::{ParamConstraints, StreamDoneMarker};
use serde_json::{Map, Value};

/// Outcome of evaluating an SSE stream against a
/// [`StreamDoneMarker`] policy. Runtime-only — never serialized to
/// etcd, so it stays in the provider crate rather than `aibp-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDoneOutcome {
    /// Stream complied with the policy.
    Ok,
    /// Required terminator was missing.
    MissingDoneMarker,
    /// Terminator was forbidden but observed.
    UnexpectedDoneMarker,
}

/// Apply `request.param_renames` to a JSON request body.
///
/// Rewrites every present top-level key whose name matches a key in
/// `renames` to the renames-map's value. Absent source keys are
/// no-ops.
///
/// **Collision semantics: source wins.** When both source and target
/// are present in the body, the source value overwrites the target.
/// Matches the established source-wins convention used by widely-deployed
/// OpenAI-compatible gateways — for the canonical
/// `max_completion_tokens → max_tokens` case the newer (source) value
/// is what the caller intended; an accidentally-leftover deprecated
/// `max_tokens` value should not shadow it.
///
/// Non-object bodies are no-ops by construction; the function does
/// not panic on `null` / array / scalar inputs.
pub fn apply_param_renames(body: &mut Value, renames: &HashMap<String, String>) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    for (from, to) in renames {
        if from == to {
            continue;
        }
        let Some(value) = obj.remove(from) else {
            continue;
        };
        // Source wins: overwrite any pre-existing target value.
        obj.insert(to.clone(), value);
    }
}

/// Apply `request.param_constraints` to a JSON request body.
///
/// Phase A handles `temperature` only — other parameter clamps are
/// added when a real upstream needs them. If the body has no
/// `temperature` field, or its value is not a number, the function
/// is a no-op (the upstream itself will surface invalid types).
pub fn apply_param_constraints(body: &mut Value, constraints: &ParamConstraints) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let Some(temp) = obj.get_mut("temperature") else {
        return;
    };
    let Some(current) = temp.as_f64() else {
        return;
    };
    let mut next = current;
    if let Some(max) = constraints.temperature_max {
        if next > max {
            next = max;
        }
    }
    if let Some(min) = constraints.temperature_min {
        if next < min {
            next = min;
        }
    }
    if next != current {
        // serde_json::Number::from_f64 returns None for NaN/Inf —
        // those aren't valid JSON anyway, so leaving the field
        // unchanged on the conversion failure is correct.
        if let Some(num) = serde_json::Number::from_f64(next) {
            *temp = Value::Number(num);
        }
    }
}

/// Apply `request.default_body_fields` to a JSON request body.
///
/// Adds each entry of `defaults` to the body when the key is absent.
/// Existing keys are left untouched (caller wins). Non-object bodies
/// are a no-op.
pub fn apply_default_body_fields(body: &mut Value, defaults: &Map<String, Value>) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    for (key, value) in defaults {
        obj.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

/// Evaluate an SSE stream's terminator against a policy.
///
/// `done_marker_seen` reports whether the stream actually emitted
/// `data: [DONE]`. Returns the resulting [`StreamDoneOutcome`] so
/// the caller decides whether to emit a synthesized terminator,
/// surface a wire-shape error, or accept silently.
pub fn apply_stream_done_marker_policy(
    policy: StreamDoneMarker,
    done_marker_seen: bool,
) -> StreamDoneOutcome {
    match (policy, done_marker_seen) {
        (StreamDoneMarker::Required, true) => StreamDoneOutcome::Ok,
        (StreamDoneMarker::Required, false) => StreamDoneOutcome::MissingDoneMarker,
        (StreamDoneMarker::Optional, _) => StreamDoneOutcome::Ok,
        (StreamDoneMarker::None, false) => StreamDoneOutcome::Ok,
        (StreamDoneMarker::None, true) => StreamDoneOutcome::UnexpectedDoneMarker,
    }
}

/// Apply `response.content_list_to_string` to a chat-completions
/// request body.
///
/// Some OpenAI-compat upstreams (Mistral on Azure AI, SambaNova,
/// Heroku) only accept `message.content` as a string. This walks
/// every entry in the top-level `messages` array and, when an
/// entry's `content` is an array of `{type:"text", text:"..."}`
/// blocks, replaces it with the concatenated text of those blocks.
///
/// Matches the common gateway `convert_content_list_to_str` behavior:
/// text blocks are concatenated with no separator. Non-text blocks (image_url,
/// audio, etc.) are skipped — same behavior as the reference — and
/// if every block is non-text the field is left as-is, since
/// flattening a vision payload to an empty string would silently
/// drop user intent.
pub fn apply_content_list_to_string(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let Some(messages) = obj.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return;
    };
    for message in messages {
        let Some(message_obj) = message.as_object_mut() else {
            continue;
        };
        let Some(content) = message_obj.get_mut("content") else {
            continue;
        };
        let Some(blocks) = content.as_array() else {
            continue;
