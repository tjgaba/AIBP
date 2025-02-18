//! Pre-dispatch quota gate shared by every LLM endpoint.
//!
//! Applies budget + multi-layer rate limiting:
//! 1. Budget pre-check (`budget::enforce_key`, from the pushed budget documents)
//! 2. API-key inline rate limit (`auth.entry.id`)
//! 3. Model inline rate limit (`model:<name>`) — when the resolved Model has one
//! 4. MCP-server rate limit (`mcp:<api_key_id>:<server>`) — on an MCP
//!    `tools/call`, the key's `mcp_rate_limits` entry for the server the
//!    call targets
//! 5. Policy-based rate limits — looked up from the snapshot's
//!    `rate_limit_policies` table. Classic rows match by scope
//!    (api_key/model/team/member/team_member); `team_member` is a
//!    per-member default for a team: it matches every key in the team
//!    but buckets the counter per `user_id`, so each member gets an
//!    independent identical quota (vs. `team`, one shared bucket).
//!    Conditional rows (AIBP-Cloud#892) match by their `conditions`
//!    tree and bucket by `group_by` — see [`match_policy_layer`] for
//!    the phase split that decides whether a row reserves at the
//!    request gate or per routing target.
//!
//! All layers use AND logic — every layer must pass or the request gets
//! 429. The returned [`MultiReservation`] commits token usage to all
//! layers and releases all concurrency permits on drop.

use aibp_core::models::{
    ConditionInput, GroupByDimension, PolicyScope, PolicyWindow, RateLimitPolicy,
};
use aibp_core::RateLimit;
use aibp_ratelimit::MultiReservation;

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Optional model rate-limit info resolved by the caller before enforce.
pub(crate) struct ModelRateLimit {
    pub name: String,
    /// The resolved entry's `display_name` — the bucket identity. Equal
    /// to `name` everywhere except a wildcard-served alias, where every
    /// caller-minted concrete name must land in the wildcard row's ONE
    /// bucket: keying on `name` there let any caller mint fresh
    /// full-size buckets per suffix, unbounded-multiplying the declared
    /// cap (the passthrough gate already keyed on `display_name`).
    pub bucket_name: String,
    pub entry_id: String,
    pub limits: Option<RateLimit>,
    /// The model's `provider` — the value of the `provider` condition
    /// dimension. `None` on routing/ensemble/semantic parents.
    pub provider: Option<String>,
    /// Whether the entry is a virtual parent (routing / ensemble /
    /// semantic): its concrete targets reserve their own model layers
    /// per attempt, so the request gate defers model-property
    /// conditional policies to the per-target phase.
    pub routing_parent: bool,
}

impl ModelRateLimit {
    /// Build from a resolved model entry. Always returns a
    /// `ModelRateLimit` carrying the model identity (name + entry ID)
    /// needed for model-scope policy matching. The inline rate limit
    /// is `None` when the model has no configured limit.
    pub fn from_model(model_name: &str, model_entry_id: &str, model: &aibp_core::Model) -> Self {
        let limits = model
            .rate_limit
            .as_ref()
            .filter(|rl| !rl.is_unrestricted())
            .cloned();
        Self {
            name: model_name.to_owned(),
            bucket_name: model.display_name.clone(),
            entry_id: model_entry_id.to_owned(),
            limits,
            provider: model.provider.clone(),
            routing_parent: model.is_routing() || model.is_ensemble() || model.is_semantic(),
        }
    }
}

/// Identity of the caller-addressed virtual parent (routing group /
/// ensemble / semantic router), forwarded by the dispatch loops into the
/// per-target condition input so `model` / `model_name` leaves match the
/// parent as well as the concrete target (AIBP-Cloud#1267).
#[derive(Clone, Copy)]
pub(crate) struct RoutingParent<'a> {
    /// The parent Model's `display_name` (the alias the caller sent).
    pub name: &'a str,
    /// The parent's resource entry id.
    pub entry_id: &'a str,
}

/// The request's condition-dimension values at this gate point. Model
/// dimensions are absent when no model is resolved (MCP, A2A) — leaves
/// on them evaluate false while OR siblings can still match.
/// `routing_parent` is set only at the per-target gate of a routing
/// dispatch; the request gate passes `None` (there the primary values
/// already ARE the requested entry).
fn condition_input<'a>(
    auth: &'a AuthenticatedKey,
    model_rl: Option<&'a ModelRateLimit>,
    routing_parent: Option<RoutingParent<'a>>,
) -> ConditionInput<'a> {
    ConditionInput {
        team: auth.key().team_id.as_deref(),
        member: auth.key().user_id.as_deref(),
        api_key: Some(&auth.entry.id),
        model: model_rl.map(|m| m.entry_id.as_str()),
        model_name: model_rl.map(|m| m.name.as_str()),
        provider: model_rl.and_then(|m| m.provider.as_deref()),
        routing_parent_model: routing_parent.map(|p| p.entry_id),
        routing_parent_model_name: routing_parent.map(|p| p.name),
        tags: Some(&auth.tags),
    }
}

/// Which scan of the policy table this is. Every policy reserves at
/// exactly one phase per attempt:
///
/// - classic rows: `model` scope rows follow the model (per target on a
///   routing dispatch), every other scope reserves at the request gate;
/// - conditional rows: rows referencing a model property reserve where
///   the concrete model is known — the request gate for a direct
///   dispatch, the per-target gate when the request entry is a
///   routing/ensemble parent (`defer_model_properties`); rows touching
///   no model property reserve once at the request gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PolicyPhase {
    Request { defer_model_properties: bool },
    ModelTarget,
}

/// One policy layer this request must reserve at the current phase.
struct PolicyLayer {
    bucket_key: String,
    limits: RateLimit,
}

/// Decide whether `policy` applies at this phase and build its bucket
/// key + effective limits. `None` = not applicable here (wrong phase,
/// unmatched, suspended is checked by the caller, or a `group_by`
/// dimension the request does not carry).
fn match_policy_layer(
    policy: &RateLimitPolicy,
    policy_entry_id: &str,
    input: &ConditionInput<'_>,
    phase: PolicyPhase,
) -> Option<PolicyLayer> {
    if policy.is_conditional() {
        return match_conditional_layer(policy, policy_entry_id, input, phase);
    }
    // —— classic form ——
    let (Some(scope), Some(scope_ref)) = (policy.scope, policy.scope_ref.as_deref()) else {
        // Load-time validation rejects formless rows; nothing to enforce.
        return None;
    };
    if matches!(phase, PolicyPhase::ModelTarget) && scope != PolicyScope::Model {
        // Request-level scopes were reserved at the request gate; only
        // the model scope follows the target.
        return None;
    }
    let applies = match scope {
        PolicyScope::ApiKey => input.api_key == Some(scope_ref),
        PolicyScope::Model => input.model == Some(scope_ref),
        PolicyScope::Team => input.team == Some(scope_ref),
        PolicyScope::Member => input.member == Some(scope_ref),
        // Per-member default for a team: matches every key whose
        // team_id == scope_ref, but only when the key carries a
        // user_id (the bucket is keyed per member below).
        PolicyScope::TeamMember => input.team == Some(scope_ref) && input.member.is_some(),
    };
    if !applies {
        return None;
    }
    let limits = classic_rate_limit(policy)?;
    if limits.is_unrestricted() {
        return None;
    }
    // Most scopes share one counter across every key the policy matches
    // (`policy:<scope>:<scope_ref>:<id>`). `team_member` appends the
    // request's `user_id` so each member of the team counts against an
    // independent identical bucket (LiteLLM's `{team_id}:{user_id}`).
    let mut bucket_key = format!("policy:{scope}:{scope_ref}:{policy_entry_id}");
    if scope == PolicyScope::TeamMember {
        if let Some(member) = input.member {
            bucket_key = format!("{bucket_key}:{member}");
        }
    }
    Some(PolicyLayer { bucket_key, limits })
}

fn match_conditional_layer(
    policy: &RateLimitPolicy,
    policy_entry_id: &str,
    input: &ConditionInput<'_>,
    phase: PolicyPhase,
) -> Option<PolicyLayer> {
    let follows_model = policy.references_model_property();
    let due_here = match phase {
        PolicyPhase::Request {
            defer_model_properties,
        } => !(follows_model && defer_model_properties),
        PolicyPhase::ModelTarget => follows_model,
    };
    if !due_here {
        return None;
    }
    if !aibp_core::models::eval_condition_nodes(
        policy.conditions.as_deref().unwrap_or_default(),
        input,
    ) {
        return None;
    }
    // Bucket: `policy:v2:<policy_id>` plus one `:<dim>=<value>` segment
    // per `group_by` dimension, in canonical order so the declared
    // order never changes the bucket identity. A matched request
    // missing a split dimension is not subject to the policy (mirrors
    // `team_member` only applying to keys carrying a `user_id`).
    let mut group_by: Vec<&GroupByDimension> = policy
        .group_by
        .as_deref()
        .unwrap_or_default()
        .iter()
        .collect();
    group_by.sort_by_key(|dim| dim.canonical_rank());
    let mut bucket_key = format!("policy:v2:{policy_entry_id}");
    for dim in group_by {
        let value = input.get_group_by(dim)?;
        bucket_key = format!("{bucket_key}:{dim}={}", escape_bucket_segment(value));
    }
    let limits = policy.limits.clone()?;
    if limits.is_unrestricted() {
        return None;
    }
    Some(PolicyLayer { bucket_key, limits })
}

/// Escape a `group_by` segment value for the bucket key. CP-written
/// values are UUIDs/catalog ids and pass through untouched; the file
/// source lets operators pick arbitrary team/member id strings, where
