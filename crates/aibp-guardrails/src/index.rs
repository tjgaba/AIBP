//! Per-request guardrail resolution.
//!
//! ## Why an index?
//!
//! Prior to P0b, every enabled guardrail in an environment applied to every
//! request — there was no scoping. P0b introduced the `guardrail_attachment`
//! table, which binds a guardrail definition to a specific scope:
//!
//! | `scope_type` | meaning |
//! |---|---|
//! | `env`        | applies to every request in the environment |
//! | `model`      | applies only when the request targets this model UUID |
//! | `mcp_server` | applies only to MCP tool calls routed to this server UUID |
//! | `api_key`    | applies only when authenticated with this API-key UUID |
//! | `team`       | applies only when the API key belongs to this team UUID |
//!
//! `GuardrailIndex` holds the pre-built runtime guardrails for a snapshot.
//! `resolve(ctx)` filters + deduplicates the entries and returns the chain
//! for one specific request without allocating until a request arrives.
//!
//! ## Priority and deduplication
//!
//! When the same guardrail UUID appears via multiple matching scopes (e.g.
//! attached at env-scope AND at model-scope), the attachment with the
//! highest `priority` number wins and the duplicate is dropped. Entries
//! are pre-sorted descending so the first match per `guardrail_id` is always
//! the highest-priority one.

use std::collections::HashSet;
use std::sync::Arc;

use aibp_core::models::GuardrailInputMessages;
use aibp_core::AppliedGuardrail;

use crate::{Guardrail, GuardrailChain};

/// Which scope dimension an attachment covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopeKind {
    Env,
    Model,
    McpServer,
    ApiKey,
    Team,
    PassthroughRoute,
}

/// One entry in the index: a pre-built runtime guardrail associated with
/// one `guardrail_attachment` row.
pub(crate) struct IndexEntry {
    /// UUID of the guardrail definition (for deduplication).
    guardrail_id: String,
    /// Operator-facing name of the guardrail definition. Carried onto the
    /// resolved chain so a `Block` verdict can be attributed to the rule
    /// that fired (#519 B.4b).
    guardrail_name: String,
    scope_kind: ScopeKind,
    /// `None` for `Env` scope; the UUID string for narrower scopes.
    scope_id: Option<String>,
    /// Higher = higher precedence. Entries are pre-sorted descending.
    priority: i32,
    guardrail: Arc<dyn Guardrail>,
    /// The row's `input_messages`, carried onto the resolved chain so a
    /// `latest_turn` rule is handed only the part of the conversation the
    /// model has not answered yet.
    input_messages: GuardrailInputMessages,
    /// The `{kind, hook}` of this entry's guardrail, captured at index-build
    /// time (the only place the domain row's `kind` + `hook_point` are in
    /// scope). `resolve` collects these from the entries it keeps so the
    /// returned chain can report which guardrails governed the request (#379).
    applied: AppliedGuardrail,
}

impl std::fmt::Debug for IndexEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexEntry")
            .field("guardrail_id", &self.guardrail_id)
            .field("scope_kind", &self.scope_kind)
            .field("scope_id", &self.scope_id)
            .field("priority", &self.priority)
            .field("guardrail", &self.guardrail.name())
            .finish()
    }
}

impl IndexEntry {
    fn applies_to(&self, ctx: &RequestContext<'_>) -> bool {
        match self.scope_kind {
            ScopeKind::Env => true,
            // `model_id` / `mcp_server_id` are empty on the requests that have
            // no such identity (an MCP tool call resolves no model; an LLM
            // request routes to no MCP server), so an attachment whose
            // `scope_id` is itself empty must NOT match everything that lacks
            // the dimension — compare only non-empty ids.
            ScopeKind::Model => matches_id(self.scope_id.as_deref(), ctx.model_id),
            ScopeKind::McpServer => matches_id(self.scope_id.as_deref(), ctx.mcp_server_id),
            ScopeKind::PassthroughRoute => {
                matches_id(self.scope_id.as_deref(), ctx.passthrough_route_id)
            }
            ScopeKind::ApiKey => self.scope_id.as_deref() == Some(ctx.api_key_id),
            ScopeKind::Team => ctx
                .team_id
                .zip(self.scope_id.as_deref())
                .map(|(ctx_team, entry_team)| ctx_team == entry_team)
                .unwrap_or(false),
        }
    }
}

/// Equality for a scope dimension a request may not carry at all: an empty
/// id on either side never matches.
fn matches_id(scope_id: Option<&str>, ctx_id: &str) -> bool {
    !ctx_id.is_empty() && scope_id == Some(ctx_id)
}

/// Per-request context used by [`GuardrailIndex::resolve`] to select and
/// deduplicate the applicable guardrails.
#[derive(Debug, Clone, Copy)]
pub struct RequestContext<'a> {
    /// UUID of the model the request targets (virtual or concrete).
    /// Empty for a request that resolves no model, such as an MCP tool call.
    pub model_id: &'a str,
    /// UUID of the registered MCP server an MCP tool call is routed to.
    /// Empty for every request that is not an MCP tool call.
    pub mcp_server_id: &'a str,
    /// UUID of the passthrough route serving the request. Empty for every
    /// request that is not passthrough-route traffic.
    pub passthrough_route_id: &'a str,
    /// UUID of the API key used to authenticate the request.
    pub api_key_id: &'a str,
    /// UUID of the team the API key belongs to. `None` if the key is not
    /// associated with a team.
    pub team_id: Option<&'a str>,
}

/// Resolves the applicable guardrail chain for a single request.
///
/// Built from a snapshot by [`crate::build::build_index_from_snapshot`].
/// Cheap to clone — all guardrail state is behind `Arc`.
#[derive(Debug, Default)]
pub struct GuardrailIndex {
    /// Pre-sorted descending by `priority`. Entries with equal priority are
    /// in stable insertion order (same as the `ResourceTable` id-sort).
    entries: Vec<IndexEntry>,
}

/// Scope specificity rank: higher = more specific → wins dedup on equal priority.
/// ApiKey > Team > Model > Env, matching the P0c spec in #379. `McpServer`
/// and `PassthroughRoute` share `Model`'s rank: the three dimensions are
/// mutually exclusive within a request (an MCP tool call resolves no model,
/// an LLM request routes to no MCP server, and passthrough-route traffic
/// resolves neither), so their relative order can never decide a
/// deduplication.
fn scope_specificity(k: &ScopeKind) -> u8 {
    match k {
        ScopeKind::ApiKey => 3,
        ScopeKind::Team => 2,
        ScopeKind::Model | ScopeKind::McpServer | ScopeKind::PassthroughRoute => 1,
        ScopeKind::Env => 0,
    }
}

impl GuardrailIndex {
    pub(crate) fn new(mut entries: Vec<IndexEntry>) -> Self {
        entries.sort_by(|a, b| {
            b.priority.cmp(&a.priority).then_with(|| {
                scope_specificity(&b.scope_kind).cmp(&scope_specificity(&a.scope_kind))
            })
        });
        Self { entries }
    }

    /// Returns the number of attachment entries in the index.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Build the chain for `ctx`.
    ///
    /// Algorithm:
    /// 1. Walk `entries` in priority order (highest first, pre-sorted).
    /// 2. Skip entries that don't match `ctx`.
    /// 3. Skip duplicates — first match per `guardrail_id` wins.
    /// 4. Collect into a `GuardrailChain`.
    ///
    /// Complexity: O(n) in the number of attachment entries.
    pub fn resolve(&self, ctx: &RequestContext<'_>) -> GuardrailChain {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut chain: Vec<(String, Arc<dyn Guardrail>, GuardrailInputMessages)> = Vec::new();
        // `applied` mirrors `chain` 1:1 — the `{kind, hook}` of each member
        // we keep, for applied-guardrail telemetry (#379). Pushed on the same
        // (matched + not-deduplicated) path so it never drifts from `chain`.
        let mut applied: Vec<AppliedGuardrail> = Vec::new();

        for entry in &self.entries {
            if !entry.applies_to(ctx) {
                continue;
            }
            if seen.contains(entry.guardrail_id.as_str()) {
                continue;
            }
            seen.insert(entry.guardrail_id.as_str());
            chain.push((
                entry.guardrail_name.clone(),
                Arc::clone(&entry.guardrail),
                entry.input_messages,
            ));
            applied.push(entry.applied.clone());
        }

        GuardrailChain::new_with_applied(chain, applied)
