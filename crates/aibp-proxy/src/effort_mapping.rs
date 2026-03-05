use std::borrow::Cow;

use aibp_core::{EffortAction, MappedEffort, Model};
use aibp_gateway::ChatFormat;
use serde_json::{json, Value};

/// How one request's effort carrier field reads to the mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Carrier<'a> {
    /// The request sets no effort: the field is absent, `null`, or empty.
    NotSet,
    /// A present, non-empty effort.
    Value(&'a str),
    /// An effort this mapping does not act on: a carrier value that is not
    /// a string, a carrier whose enclosing object is not one, or an effort
    /// the request stated some other way. Left exactly as it arrived.
    Foreign,
}

fn read_carrier(value: Option<&Value>) -> Carrier<'_> {
    match value {
        None | Some(Value::Null) => Carrier::NotSet,
        Some(Value::String(effort)) if effort.is_empty() => Carrier::NotSet,
        Some(Value::String(effort)) => Carrier::Value(effort),
        Some(_) => Carrier::Foreign,
    }
}

fn resolve<'m>(carrier: Carrier<'_>, model: &'m Model) -> EffortAction<'m> {
    match carrier {
        Carrier::Foreign => EffortAction::Keep,
        Carrier::NotSet => model.mapped_effort(None),
        Carrier::Value(effort) => model.mapped_effort(Some(effort)),
    }
}

/// Whether the mapped value is what the request already carries, so the
/// caller's request can go upstream untouched.
fn already_sends(carrier: Carrier<'_>, mapped: &str) -> bool {
    matches!(carrier, Carrier::Value(effort) if effort == mapped)
}

/// Apply the final direct target's mapping to an OpenAI Chat Completions
/// request. The caller-owned request stays untouched so retries against a
/// different target always start from the original effort.
pub(crate) fn chat_request<'a>(request: &'a ChatFormat, model: &Model) -> Cow<'a, ChatFormat> {
    let carrier = read_carrier(request.extra.get("reasoning_effort"));
    match resolve(carrier, model) {
        EffortAction::Keep => Cow::Borrowed(request),
        EffortAction::Set(mapped) if already_sends(carrier, mapped) => Cow::Borrowed(request),
        EffortAction::Set(mapped) => {
            let mut outbound = request.clone();
            outbound
                .extra
                .insert("reasoning_effort".to_string(), mapped.into());
            Cow::Owned(outbound)
        }
        EffortAction::Remove => {
            let mut outbound = request.clone();
            outbound.extra.remove("reasoning_effort");
            Cow::Owned(outbound)
        }
    }
}

/// Apply the final direct target's mapping to an Anthropic Messages
/// request, reporting what it did so a cross-provider dispatch can honor
/// a removal.
///
/// `output_config.effort` is the only effort this mapping reads or
/// rewrites; a target that receives the Anthropic body itself goes
/// through [`anthropic_native_request`], which writes a thinking budget
/// instead on the Claude families that reject the effort. A `thinking` block is not an effort setting here — clients
/// send one on every request and state an effort only when their user
/// picked one — so a request carrying `thinking` and no
/// `output_config.effort` sets no effort and takes the `""` entry.
///
/// The single exception, and the only time this mapping looks at
/// `thinking` at all: a request that turned reasoning off outright is
/// never given a tier. Pairing one with `thinking.type: "disabled"`
/// builds a request the upstream rejects above the `high` tier, so no
/// entry writes one — neither the `""` entry injecting into a request
/// that set no effort, nor an exact or `"*"` entry rewriting one that
/// did. Matching is unaffected; only the write is skipped. A removal
/// still applies, because dropping the effort cannot contradict the
/// opt-out. `translate_reasoning_effort_to_anthropic` refuses to build
/// the same pair from the other direction.
///
/// A cross-provider dispatch resolves `thinking` into an upstream
/// reasoning effort of its own (`reasoning_effort_for`, in
/// `aibp-provider-anthropic`), after this mapping and out of its reach.
/// [`MappedEffort::Removed`] is what stops that resolution from putting
/// back an effort an entry just removed; `disabled` resolves to the
/// `none` effort there whatever this decided.
pub(crate) fn anthropic_request<'a>(
    body: &'a Value,
    model: &Model,
) -> (Cow<'a, Value>, MappedEffort) {
    let carrier = json_carrier(body, "output_config", "effort");
    if thinking_is_disabled(body) && matches!(resolve(carrier, model), EffortAction::Set(_)) {
        return (Cow::Borrowed(body), MappedEffort::AsWritten);
    }
    json_request(body, model, "output_config", "effort", carrier)
}

/// [`anthropic_request`] for a target that receives the Anthropic body
/// itself (`/v1/messages` passthrough and `/v1/messages/count_tokens`).
///
/// On a Claude family that rejects `output_config.effort` (Haiku 4.5,
/// Sonnet 4.5 and earlier — see
/// [`aibp_provider_anthropic::wire::rejects_effort_parameter`]), an
/// effort this mapping would inject into a request that set none becomes
/// the same thinking budget the chat bridge sends there instead, or is
/// dropped when no budget fits. A `thinking` block the caller sent wins
/// and the request goes upstream as written. An effort the caller set
/// natively and every other model take [`anthropic_request`] unchanged.
///
/// `sends_max_tokens` is false for the token-counting route, whose body
/// carries no `max_tokens`; elsewhere a request without one gets the
/// budget plus the default answer allowance, as on the chat bridge.
pub(crate) fn anthropic_native_request<'a>(
    body: &'a Value,
    model: &Model,
    sends_max_tokens: bool,
) -> (Cow<'a, Value>, MappedEffort) {
    use aibp_provider_anthropic::wire::{rejects_effort_parameter, thinking_budget_for};

    let carrier = json_carrier(body, "output_config", "effort");
    if carrier != Carrier::NotSet
        || !model
            .model_name
            .as_deref()
            // A platform model id (`us.anthropic.claude-haiku-4-5-…`) names
            // its Claude family inside it.
            .map(aibp_provider_anthropic::platform::claude_name)
            .is_some_and(rejects_effort_parameter)
    {
        return anthropic_request(body, model);
    }
    let EffortAction::Set(mapped) = resolve(carrier, model) else {
        return anthropic_request(body, model);
    };
    if body.get("thinking").is_some() {
        return (Cow::Borrowed(body), MappedEffort::AsWritten);
    }
    let max_tokens = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map(|m| u32::try_from(m).unwrap_or(u32::MAX));
    // An unrecognised tier has no budget, and this family rejects the
    // effort, so nothing is sent — as on the chat bridge.
    let Some(budget) = thinking_budget_for(mapped, max_tokens) else {
        return (Cow::Borrowed(body), MappedEffort::AsWritten);
    };
    let mut outbound = body.clone();
    let root = outbound
        .as_object_mut()
        .expect("a NotSet carrier is read off an object body");
    root.insert(
        "thinking".to_string(),
        json!({"type": "enabled", "budget_tokens": budget.budget_tokens}),
    );
    if let (true, Some(required)) = (sends_max_tokens, budget.required_max_tokens) {
        root.insert("max_tokens".to_string(), required.into());
    }
    (Cow::Owned(outbound), MappedEffort::AsWritten)
}

/// Whether the request turned reasoning off outright.
fn thinking_is_disabled(body: &Value) -> bool {
    body.get("thinking")
        .and_then(|thinking| thinking.get("type"))
        .and_then(Value::as_str)
        == Some("disabled")
}

/// Apply the final direct target's mapping to an OpenAI Responses request.
pub(crate) fn responses_request<'a>(body: &'a Value, model: &Model) -> Cow<'a, Value> {
    let carrier = json_carrier(body, "reasoning", "effort");
    json_request(body, model, "reasoning", "effort", carrier).0
}

