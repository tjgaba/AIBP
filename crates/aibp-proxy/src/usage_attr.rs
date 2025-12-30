//! Per-ProviderKey telemetry attribution shared by every request handler's
//! usage-event emitter (AIBP-Cloud#867 + non-chat parity follow-up).
//!
//! The five attribution fields — `provider_kind` / `provider_featured` /
//! `branded_provider` / `pk_label` / `byo_label` — are sourced from the
//! resolved ProviderKey's `telemetry_tags` at emit time. Centralising the
//! snapshot lookup AND the wire-field mapping here keeps the handler family
//! (chat / messages / responses / completions / embeddings / rerank / audio /
//! images) from drifting apart again — the exact bug #867 fixed for
//! `/v1/responses` after it had already been fixed for chat + messages.
//!
//! [`ResolvedPk`] is the second half of that anti-drift move (#941): the
//! attempt's ProviderKey row is looked up ONCE per completion and the
//! result is handed to every terminal emitter, so the metric label and
//! the usage-event attribution can neither disagree nor pay for the same
//! `DashMap` read three times.

use std::borrow::Cow;
use std::sync::Arc;

use aibp_core::{AibpSnapshot, ProviderKey, ResourceEntry};
use aibp_obs::{UsageEvent, UsageEventLabels};

use crate::chat::sanitize_tag;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::operation::Surface;
use crate::state::ProxyState;

/// The request's ENFORCE-mode guardrail audit handle (AIBP-Cloud#1330),
/// cloned off the resolved chain with
/// [`GuardrailChain::audit_log`](aibp_guardrails::GuardrailChain::audit_log)
/// at the point the chain is resolved.
///
/// Threaded rather than re-derived because the read has to happen at
/// terminal-event time, which is routinely a different frame from the
/// chain's: a streaming emitter runs from a `move` closure after the
/// handler returned, and `chat.rs` erases its chain to `Arc<dyn Guardrail>`
/// before the output hook even runs. `None` — no chain resolved, the
/// dominant guardrail-free deployment — reads identically to an empty
/// snapshot, so no call site needs to branch on it.
pub(crate) type GuardrailAudit = Option<Arc<aibp_guardrails::GuardrailAuditLog>>;

/// Snapshot `audit` into a terminal `UsageEvent`'s
/// `guardrail_enforced_hits`.
///
/// Terminal events only: guardrails run once per request, not once per
/// attempt, so stamping a per-attempt event would report the same hit
/// once per retry.
///
/// Reading does not consume the log, and that is load-bearing rather than
/// incidental: the retrying families call this from emitters that also
/// serve superseded attempts, and a destructive read would leave whichever
/// event happened to go out first holding the only copy.
pub(crate) fn enforced_hits(audit: &GuardrailAudit) -> Vec<aibp_core::GuardrailEnforcedHit> {
    audit.as_ref().map(|a| a.snapshot()).unwrap_or_default()
}

/// Snapshot `audit` into a `UsageEvent`'s `applied_guardrails`: the
/// `{kind, hook}` set of the chain the request resolved.
///
/// The failure path reads it here rather than off the chain because the
/// chain is resolved inside a dispatch frame the `Err` has already left,
/// and a guardrail refusal — the one failure whose row an operator is
/// certain to open — would otherwise claim that no guardrail governed it.
pub(crate) fn applied_guardrails(audit: &GuardrailAudit) -> Vec<aibp_core::AppliedGuardrail> {
    audit
        .as_ref()
        .map(|a| a.applied().to_vec())
        .unwrap_or_default()
}

/// Snapshot `audit` into a `UsageEvent`'s `guardrail_bypassed_reason`:
/// the bounded tag of the first guardrail this request failed OPEN on,
/// empty when none did.
///
/// Not terminal-only, unlike [`enforced_hits`]. A bypass says the request
/// went upstream unscreened, which is true of every attempt the request
/// made, and `chat.rs` has stamped it on its per-attempt events since the
/// field existed — a retry that dropped it would read as a screened
/// attempt.
///
/// `chat.rs` keeps threading its own copy instead of calling this: it
/// hands the value to per-attempt and ensemble sub-call emitters at
/// points where the value is deliberately the one captured EARLIER in the
/// request, which a request-scoped snapshot cannot express.
pub(crate) fn bypass_reason(audit: &GuardrailAudit) -> String {
    audit
        .as_ref()
        .and_then(|a| a.bypass_reason())
        .unwrap_or_default()
}

/// Snapshot `audit` into a terminal `UsageEvent`'s `guardrail_scores`
/// (AIBP-Cloud#1467). Same handle, same terminal-only rule and same
/// non-destructive read as [`enforced_hits`] — a scoring guardrail runs
/// once per request, so a per-attempt event would repeat its numbers once
/// per retry and make a single screening look like several.
pub(crate) fn guardrail_scores(audit: &GuardrailAudit) -> Vec<aibp_core::GuardrailScore> {
    audit
        .as_ref()
        .map(|a| a.score_snapshot())
        .unwrap_or_default()
}

/// [`guardrail_scores`] for the retrying families — see
/// [`terminal_enforced_hits`].
pub(crate) fn terminal_guardrail_scores(
    terminal: bool,
    audit: &GuardrailAudit,
) -> Vec<aibp_core::GuardrailScore> {
    if terminal {
        guardrail_scores(audit)
    } else {
        Vec::new()
    }
}

/// [`enforced_hits`] for the retrying families (chat / messages /
/// responses), whose emitters serve both the terminal event and the
/// superseded per-attempt ones and are told which they are building.
///
/// Written as one helper rather than an `if` at each emitter so the rule
/// — request-scoped attribution rides the terminal event only — is stated
/// once and cannot be applied inconsistently across the three.
pub(crate) fn terminal_enforced_hits(
    terminal: bool,
    audit: &GuardrailAudit,
) -> Vec<aibp_core::GuardrailEnforcedHit> {
    if terminal {
        enforced_hits(audit)
    } else {
        Vec::new()
    }
}

/// Stamp how the caller established its principal onto a usage event.
///
/// The ordinary credential path leaves the field empty (the shape on the
/// wire for the overwhelming majority of events); a principal inherited
/// from an entry's anonymous configuration is marked, so a key that
/// doubles as an anonymous principal can still be told apart in the
/// usage record. Every handler that can serve an anonymous caller —
/// today `/mcp` and the passthrough routes — calls this on its emitter.
pub(crate) fn apply_auth_type(event: &mut UsageEvent, auth: &crate::auth::AuthenticatedKey) {
    if auth.anonymous {
        event.auth_type = "anonymous".to_string();
    }
}

/// The provider's own response object `id`, read off a JSON response body —
/// OpenAI's `chat.completion.id`, a Responses-API `resp_…`, a legacy
/// completions `cmpl-…`, a Cohere rerank `id`.
///
/// AIBP-Cloud#1289 keeps three ids strictly separate: this one, the
/// gateway's own `request_id`, and the provider's HTTP transport header id.
/// None of them may stand in for another, and an absent id stays absent — a
/// synthesised value would send an operator hunting in the provider's console
/// for a call that never happened there. Empty is a normal outcome:
/// embeddings / audio / images carry no id in their response shape at all, an
/// errored call has no response object, and a cache hit never reached a
/// provider.
///
/// The value is upstream-controlled and reaches both a log line and cp-api's
/// `dpmgr_usage_events`, so it goes through [`sanitize_tag`] (control chars
/// stripped, 256-char cap) — an unescaped newline in an id would otherwise
/// let an upstream forge whole log records.
pub(crate) fn provider_response_id(body: &serde_json::Value) -> String {
    sanitize_provider_response_id(body.get("id").and_then(|v| v.as_str()).unwrap_or_default())
}

/// [`provider_response_id`] for a value already decoded into a typed struct
/// (a bridge `Response.id`, a stream chunk `id`). Every producer must route
/// through one of the two, or the cap and control-char stripping the field's
/// consumers assume are not actually applied to that path.
pub(crate) fn sanitize_provider_response_id(id: &str) -> String {
    if id.is_empty() {
        return String::new();
    }
    sanitize_tag(id.to_string())
}

/// Label value the `provider_key_id` / `provider_key_name` pair falls back
/// to when the request never resolved a ProviderKey. Matches
/// `request_metrics::UNKNOWN` and [`PkLabels::default`].
pub(crate) const UNKNOWN_PK: &str = "unknown";

/// The attempt's ProviderKey, resolved ONCE per completion.
///
/// Three terminal emitters want something off the same row: `record` and
/// `record_usage` want the readable `provider_key_name` label (#890 req-3),
/// and the usage-event emitters want `telemetry_tags` (AIBP-Cloud#867).
/// Each used to look the row up itself — three `DashMap` reads and two
/// `display_name` clones for one request (#941). Resolving here and passing
/// the result down replaces them with one read, and makes the two emits
/// provably agree: they now read the same row observation, not two lookups
/// that a concurrent snapshot swap can separate.
///
/// The borrow is the anti-drift device: [`crate::request_metrics::Upstream`]
/// takes [`PkLabels`], not a bare id, so a new call site cannot reintroduce
/// a per-emit lookup without saying so.
pub(crate) struct ResolvedPk<'a> {
    id: &'a str,
    /// `display_name`, control-char stripped and length-capped via
    /// [`sanitize_tag`]; [`UNKNOWN_PK`] when the id is empty, unresolved
    /// or names a row with a blank display name. Borrowed in the
    /// fallback case so the common pre-dispatch failure allocates nothing.
    name: Cow<'a, str>,
    /// The upstream wire protocol this key dispatches through
    /// (AIBP-Cloud#1403) — [`aibp_gateway::upstream_protocol`] of the
    /// resolved row, [`aibp_gateway::UPSTREAM_PROTOCOL_UNKNOWN`] when
    /// there is no row. Computed HERE rather than at the emit so it
    /// rides along with the id and name the same row produced, on the
    /// one snapshot read this type exists to make.
    protocol: &'static str,
    entry: Option<Arc<ResourceEntry<ProviderKey>>>,
}

impl<'a> ResolvedPk<'a> {
    /// Look the row up once. `id` reaches the metric label verbatim —
    /// including the empty string the pre-dispatch failure paths pass —
    /// so the emitted series is byte-identical to the per-emitter lookups
    /// this replaced.
    pub(crate) fn resolve(snap: &AibpSnapshot, id: &'a str) -> Self {
        let entry = if id.is_empty() {
            None
        } else {
            snap.provider_keys.get_by_id(id)
        };
        let name = match entry.as_ref() {
            Some(e) => {
                let name = sanitize_tag(e.value.display_name.clone());
                if name.is_empty() {
                    Cow::Borrowed(UNKNOWN_PK)
                } else {
                    Cow::Owned(name)
                }
            }
            None => Cow::Borrowed(UNKNOWN_PK),
        };
        let protocol = entry
            .as_ref()
            .map(|e| aibp_gateway::upstream_protocol(&e.value))
            .unwrap_or(aibp_gateway::UPSTREAM_PROTOCOL_UNKNOWN);
        Self {
            id,
            name,
            protocol,
            entry,
        }
    }

    /// A completion that never reached a ProviderKey — the pre-dispatch
    /// rejections and the endpoints that have no upstream key at all.
    /// Same labels the per-emitter lookup produced for an empty id, with
    /// no snapshot read.
    pub(crate) fn unresolved() -> ResolvedPk<'static> {
        ResolvedPk {
            id: "",
            name: Cow::Borrowed(UNKNOWN_PK),
            protocol: aibp_gateway::UPSTREAM_PROTOCOL_UNKNOWN,
            entry: None,
        }
    }

    /// The ProviderKey dimensions of the metric label set.
    pub(crate) fn labels(&self) -> PkLabels<'_> {
        PkLabels {
            id: self.id,
            name: &self.name,
            protocol: self.protocol,
        }
    }

    /// Attribution tags for the usage event. Cloned on demand: the tag
    /// strings only reach the wire on the paths that emit an event, so a
    /// bare metric emit pays nothing for them. An unresolved key yields
    /// the default (all-empty) tags, which skip-serialize to wire NULL.
    pub(crate) fn telemetry_tags(&self) -> aibp_core::TelemetryTags {
        self.entry
            .as_ref()
            .map(|e| e.value.telemetry_tags.clone())
            .unwrap_or_default()
    }
}

/// The ProviderKey dimensions of a metric label set: the id, the
/// readable name, and the upstream wire protocol — all three functions
/// of one ProviderKey row, so the trio adds no series beyond the id.
///
/// The fields are private on purpose. [`ResolvedPk::labels`] and
/// [`PkLabels::default`] are the only ways to build one, so a name or a
/// protocol can never be paired with an id it was not read off — which
/// is the whole reason `Upstream` takes this type instead of a bare id.
#[derive(Clone, Copy)]
pub(crate) struct PkLabels<'a> {
    id: &'a str,
    name: &'a str,
    protocol: &'static str,
}

impl<'a> PkLabels<'a> {
    /// Rebuild the labels from their parts, for a sample recorded after the
    /// `ResolvedPk` that produced them is gone (a parked stream sample).
    pub(crate) fn from_parts(id: &'a str, name: &'a str, protocol: &'static str) -> Self {
        Self { id, name, protocol }
    }

    pub(crate) fn id(self) -> &'a str {
        self.id
    }

    pub(crate) fn name(self) -> &'a str {
        self.name
    }

    /// The `upstream_protocol` label (AIBP-Cloud#1403).
    pub(crate) fn protocol(self) -> &'static str {
        self.protocol
    }
}

impl Default for PkLabels<'_> {
    fn default() -> Self {
        Self {
            id: UNKNOWN_PK,
            name: UNKNOWN_PK,
            protocol: aibp_gateway::UPSTREAM_PROTOCOL_UNKNOWN,
        }
    }
}

/// The exporter set a terminal emit fans out to.
///
/// Deliberately NOT read off the request's frozen snapshot (#941 audit
/// M1). Exporter membership is a delivery-authorization decision, not a
/// label: an operator who deletes an exporter — say one configured for
/// full content capture, pointed at the wrong tenant — must stop it
/// receiving events, including captured prompt and response text, from
/// requests that are still in flight. A frozen list would keep feeding it
/// for as long as the longest request runs.
///
/// The zero-config fast path still pays nothing: the emptiness check is
/// one relaxed atomic load on the request's own snapshot
/// (`ResourceTable::is_empty`), so a deployment with no exporters
/// configured never reaches the reload.
pub(crate) fn live_exporters(
    state: &ProxyState,
    snap: &AibpSnapshot,
) -> Vec<Arc<ResourceEntry<aibp_core::ObservabilityExporter>>> {
    if snap.observability_exporters.is_empty() {
        return Vec::new();
    }
    state.snapshot.load().observability_exporters.entries()
}

/// Total token cost of a request as committed against TPM/TPD rate limits
/// (and reported as the prometheus usage total): prompt + completion +
/// Anthropic cache creation/read. Anthropic reports cache tokens as counters
/// SEPARATE from `input_tokens`, so a prompt+completion sum silently
/// undercounts cached traffic — the OpenAI bridge already folds them into
/// `total_tokens` (#679) and the CP display total includes them (#906); this
/// keeps the native `/v1/messages` and `/v1/responses` commits consistent
/// (AIBP-Cloud#995). OpenAI's `cached_tokens` is a subset of
/// `prompt_tokens` and is deliberately NOT an input here.
pub(crate) fn total_tokens_with_cache(
    prompt_tokens: u32,
    completion_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
) -> u64 {
    u64::from(prompt_tokens)
        + u64::from(completion_tokens)
        + u64::from(cache_creation_tokens)
        + u64::from(cache_read_tokens)
}

/// The `total_tokens` a JSON `usage` object reports, verbatim — the value
/// `UsageEvent::total_tokens` records (`UsageStats::upstream_total_tokens`).
/// `None` when the object carries none: the event leaves the field unset
/// then, and is never given a total summed here.
pub(crate) fn reported_total_tokens(usage: Option<&serde_json::Value>) -> Option<u32> {
    usage
        .and_then(|u| u.get("total_tokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|n| n.min(u64::from(u32::MAX)) as u32)
}

/// The upstream total of a usage record built from several reports (a
/// realtime session's frames, a batch's output lines): their sum, standing
/// only while every report that counted tokens carried a total.
#[derive(Debug, Default)]
pub(crate) struct ReportedTotalSum {
    sum: u64,
    unreported: bool,
}

impl ReportedTotalSum {
    /// Fold one report in. A report that counted no tokens (a cancelled
    /// response's empty usage) neither adds nor breaks the total.
    pub(crate) fn add(&mut self, usage: &serde_json::Value, counted_tokens: bool) {
        match reported_total_tokens(Some(usage)) {
            Some(total) => self.sum += u64::from(total),
            None if counted_tokens => self.unreported = true,
            None => {}
        }
    }

    /// The value the usage event records; 0 (unset) without a total.
    pub(crate) fn recorded(&self) -> u32 {
        if self.unreported {
            0
        } else {
            self.sum.min(u64::from(u32::MAX)) as u32
        }
    }
}

/// The `model` metric label for a request whose client-supplied `model`
/// field never resolved to a configured model (e.g. model-not-found). See
/// [`metric_model_label`].
pub const UNRESOLVED_MODEL_LABEL: &str = "unresolved";

/// Bound the `model` metric label to the configured set. A request's `model`
/// field is arbitrary caller-controlled text until it resolves against the
/// snapshot; feeding the raw value into a Prometheus label lets a caller
/// explode metric cardinality. Three outcomes:
/// - an exact configured name (direct or virtual router — both live in
///   `models`) labels as itself;
/// - a name only a WILDCARD row serves labels as that row's `display_name`
///   (`openai/*`) — the caller can mint unlimited concrete suffixes, so the
///   configured row is the only bounded identity, and it keeps success and
///   failure series for one row under one label;
/// - anything else is the fixed [`UNRESOLVED_MODEL_LABEL`] sentinel.
///
/// This is the typed-endpoint analogue of passthrough's
/// `PASSTHROUGH_MODEL_LABEL` guard (#451); `request_metrics::record` /
/// `record_usage` apply it at the emit chokepoint so no handler family
/// member can drift.
pub(crate) fn metric_model_label<'a>(snap: &AibpSnapshot, model_name: &'a str) -> Cow<'a, str> {
    if snap.models.get_by_name(model_name).is_some() {
        return Cow::Borrowed(model_name);
    }
    match crate::model_resolve::wildcard_row_name(snap, model_name) {
        Some(row) => Cow::Owned(row),
        None => Cow::Borrowed(UNRESOLVED_MODEL_LABEL),
    }
}

/// Fixed non-model surface labels the emit chokepoint must pass through
/// byte-identical: rewriting any of these would silently split every
/// series that carries it (the `unknown` note below) and merge distinct
/// surfaces into the `unresolved` bucket. Also an O(1) short-circuit so
/// the tunnel hot paths (passthrough / MCP / A2A / jobs) never pay the
/// wildcard scan.
const FIXED_SURFACE_MODEL_LABELS: &[&str] = &[
    UNRESOLVED_MODEL_LABEL,
    "passthrough",
    "mcp",
    "a2a",
    "unknown",
    "files",
    "batches",
    "fine_tuning",
];

/// The `(model, upstream_model)` label pair for the emit chokepoint —
/// COLLAPSE-ONLY: a name only a wildcard row serves folds to the row's
/// `(display_name, model_name template)` (both halves of a wildcard hit
/// are caller-derived); every other value passes through verbatim.
/// Sentinel fallbacks stay a HANDLER decision (`metric_model_label` on
/// the pre-resolution error paths) — the chokepoint must never rewrite
/// a caller's fixed surface label.
pub(crate) fn metric_model_label_pair<'a>(
    snap: &AibpSnapshot,
    model_name: &'a str,
    upstream_model: &'a str,
) -> (Cow<'a, str>, Cow<'a, str>) {
    if FIXED_SURFACE_MODEL_LABELS.contains(&model_name)
        || snap.models.get_by_name(model_name).is_some()
    {
        return (Cow::Borrowed(model_name), Cow::Borrowed(upstream_model));
    }
    match crate::model_resolve::wildcard_row_identity(snap, model_name) {
        Some((row, template)) => (Cow::Owned(row), Cow::Owned(template)),
        None => (Cow::Borrowed(model_name), Cow::Borrowed(upstream_model)),
    }
}

/// Stamp the five per-PK attribution fields onto an in-progress UsageEvent,
