//! Turn raw etcd entries into a typed [`AibpSnapshot`].
//!
//! Flow:
//! 1. parse the key → `(kind, id)`
//! 2. validate the value against the kind's **lenient** JSON Schema —
//!    types, required fields, ranges and closed enums are enforced;
//!    unknown fields are not
//! 3. deserialise into the typed struct via `serde_ignored`, collecting
//!    the paths of any fields serde had to ignore
//! 4. insert into the appropriate [`ResourceTable`]
//!
//! Every row lands in one of three compatibility states (issue #871):
//!
//! - **incompatible** (RED): step 2 or 3 fails — the row is skipped and
//!   logged at ERROR, as today's contract genuinely cannot represent it;
//! - **partially compatible** (YELLOW): the row loaded but carried fields
//!   this build does not know — typically written by a newer control
//!   plane. It serves with those fields ignored, and the ignored paths
//!   are reported through [`BuildStats::partially_compatible`];
//! - fully compatible (GREEN): exact match, no signal.
//!
//! Rejected payloads are skipped, not fatal — this matches spec §2:
//! "the gateway does not abort on a single bad entry; it serves the
//! rest."

use aibp_core::models::{
    validate_a2a_agent_lenient, validate_apikey_lenient, validate_cache_policy_lenient,
    validate_claim_mapping_lenient, validate_guardrail_attachment_lenient,
    validate_guardrail_lenient, validate_mcp_auth_settings_lenient, validate_mcp_policy_lenient,
    validate_mcp_server_lenient, validate_model_lenient, validate_observability_exporter_lenient,
    validate_oidc_provider_lenient, validate_passthrough_route_lenient,
    validate_provider_key_lenient, validate_rate_limit_policy_lenient, A2aAgent, ApiKey,
    CachePolicy, ClaimMapping, Guardrail, GuardrailAttachment, McpAuthSettings, McpPolicy,
    McpServer, Model, ObservabilityExporter, OidcProvider, PassthroughRoute, ProviderKey,
    RateLimitPolicy, SchemaError,
};
use aibp_core::models::{
    validate_budget_lenient, validate_budget_policy_lenient, validate_pricing_lenient,
    validate_team_lenient, validate_user_lenient, Budget, BudgetPolicy, Pricing, Team, User,
};
use aibp_core::resource::ResourceEntry;
use aibp_core::AibpSnapshot;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::key::{PrefixScope, PrefixSet, ScopedKey};
use crate::provider::RawEntry;

/// Why the loader skipped an entry. Surfaced in [`RejectedEntry`] so
/// the heartbeat / health surface can tell operators what kind of
/// problem hit each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectionKind {
    /// Key didn't match the `<prefix>/<kind>/<id>` shape.
    BadKey,
    /// Value bytes didn't parse as JSON.
    NonJson,
    /// JSON parsed but failed the kind's JSON Schema.
    SchemaFailed,
    /// JSON Schema passed but serde deserialization refused — e.g. a
    /// duplicate field via a rename alias, or an unknown field inside a
    /// tagged enum whose shape stays closed.
    ParseFailed,
    /// Key referenced a `kind` segment we don't know about. Logged at
    /// debug normally but counted here so unknown kinds show up too.
    UnknownKind,
}

impl RejectionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BadKey => "bad_key",
            Self::NonJson => "non_json",
            Self::SchemaFailed => "schema_failed",
            Self::ParseFailed => "parse_failed",
            Self::UnknownKind => "unknown_kind",
        }
    }
}

/// One rejected etcd entry. Captured by the loader on every skip path
/// so the data plane can report back to the control plane via heartbeat
/// — without this signal a user who saved an invalid row in the
/// dashboard sees "Saved successfully" but has no way to learn the DP
/// dropped it. See issue #115.
///
/// `timestamp_unix_secs` is wall-clock seconds-since-epoch so the
/// heartbeat / dashboard can age-out old rejections without parsing
/// a [`SystemTime`] across the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedEntry {
    pub key: String,
    pub kind: RejectionKind,
    pub error: String,
    pub timestamp_unix_secs: u64,
    /// Unix seconds since when this key has been serving its last known
    /// good value instead of the rejected bytes (#871). Always `None` as
    /// produced by the loader — the supervisor joins its retained
    /// stale-serving state in on read, so the heartbeat reports the
    /// staleness age next to the rejection.
    pub stale_serving_since_unix_secs: Option<u64>,
}

impl RejectedEntry {
    fn new(key: impl Into<String>, kind: RejectionKind, error: impl Into<String>) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            key: key.into(),
            kind,
            error: error.into(),
            timestamp_unix_secs: now,
            stale_serving_since_unix_secs: None,
        }
    }
}

/// One unknown-field observation from a row that still loaded — the
/// YELLOW ("partially compatible") state of issue #871. Aggregated per
/// (kind, field path) with a row count, never per row, so a fleet-wide
/// additive CP change produces one entry per field instead of one per
/// resource. Kept apart from [`RejectedEntry`] so YELLOW volume can
/// never evict RED entries from the retained rejection buffer.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PartialCompatEntry {
    /// Resource kind segment as it appears in the etcd key
    /// (e.g. `api_keys`).
    pub kind: String,
    /// Dotted path of the ignored field inside the document
    /// (e.g. `quota_profile` or `rate_limit.burst`). Array indices are
    /// normalized to a `[]` segment (`routing.targets.[].priority`) so the
    /// entry count is bounded by the document shape, not the data volume.
    pub field: String,
    /// Number of rows of this kind carrying this unknown field in the
    /// build.
    pub count: usize,
}

/// The unknown fields one loaded row carried, keyed by its full etcd
/// key. This is the per-row form the supervisor merges into its
/// retained YELLOW state on incremental watch events (a re-put of the
/// same key replaces its entry; a delete removes it); the aggregated
/// [`PartialCompatEntry`] form is derived from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialCompatRow {
    /// Full etcd key of the row.
    pub key: String,
    /// Resource kind segment (e.g. `api_keys`).
    pub kind: String,
    /// Ignored field paths, index-normalized and deduplicated, sorted.
    pub fields: Vec<String>,
}

/// Aggregate per-row unknown-field observations into the reporting form:
/// one entry per (kind, field path) with the number of rows carrying it,
/// sorted by kind then field.
pub fn aggregate_partial_compat(rows: &[PartialCompatRow]) -> Vec<PartialCompatEntry> {
    let mut counts: std::collections::BTreeMap<(&str, &str), usize> = Default::default();
    for row in rows {
        for field in &row.fields {
            *counts
                .entry((row.kind.as_str(), field.as_str()))
                .or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .map(|((kind, field), count)| PartialCompatEntry {
            kind: kind.to_string(),
            field: field.to_string(),
            count,
        })
        .collect()
}

/// Counts of rejected entries during a build, plus the rejection
/// list itself. The counts stay handy for metrics; the list is what
/// the heartbeat sends upstream so the dashboard can show "your DP
/// rejected these resources, here's why."
///
/// `Copy` is dropped because the rejections vec can be large; existing
/// call sites that took `BuildStats` by value continue to work via
/// the auto-derived `Clone` (only invoked explicitly when needed).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BuildStats {
    pub accepted: usize,
    pub schema_rejected: usize,
    pub parse_rejected: usize,
    pub unknown_kind: usize,
    pub key_rejected: usize,
    /// Detailed reject list. One entry per skipped row, in the order
    /// the loader processed them. Capacity is whatever the caller's
    /// upstream provider feeds in; the supervisor caps its retained
    /// buffer separately.
    pub rejections: Vec<RejectedEntry>,
    /// Unknown-field observations from rows that loaded anyway,
    /// aggregated per (kind, field path). Empty when every row matched
    /// its schema exactly.
    pub partially_compatible: Vec<PartialCompatEntry>,
    /// The same observations in per-row form (etcd key → ignored
    /// fields), for the supervisor's incremental watch-event merging.
    pub partial_rows: Vec<PartialCompatRow>,
}

/// Build a fresh snapshot from raw entries. Never fails — bad rows are
/// counted in [`BuildStats`] and skipped. The prefix set both strips the
/// prefix before key parsing and decides which prefix a key came from,
/// which is what selects the table a `pricing` row lands in.
pub fn build_snapshot(prefixes: &PrefixSet, entries: &[RawEntry]) -> (AibpSnapshot, BuildStats) {
    let snapshot = AibpSnapshot::new();
    let mut stats = BuildStats::default();

    for raw in entries {
        let parsed = match prefixes.resolve(&raw.key) {
            Ok(k) => k,
            Err(err) => {
                tracing::warn!(key = %raw.key, error = %err, "skipping etcd entry with bad key");
                stats.key_rejected += 1;
                stats.rejections.push(RejectedEntry::new(
                    raw.key.clone(),
                    RejectionKind::BadKey,
                    err.to_string(),
                ));
                continue;
            }
        };

        let value: Value = match serde_json::from_slice(&raw.value) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(key = %raw.key, error = %err, "skipping non-JSON etcd entry");
                stats.parse_rejected += 1;
                stats.rejections.push(RejectedEntry::new(
                    raw.key.clone(),
                    RejectionKind::NonJson,
                    err.to_string(),
                ));
                continue;
            }
        };

        // The shared catalog carries prices and nothing else. Anything
        // else written there is refused outright rather than loaded into
        // the environment's tables: the global prefix is written by a
        // different authority, and every other kind is environment-scoped
        // by definition.
        //
        // This reports `UnknownKind`, which since #1207 the status handle
        // treats as forward compatibility: the row lands in `unknown_kinds[]`
        // and does NOT flip `aibp_config_last_reload_successful`, even when
        // the kind is one this build knows perfectly well and is merely
        // misplaced. Deliberate, and the divergence it creates is bounded:
        // the control plane's own filter only suppresses a kind no released
        // gateway reads (`dpfloor.UnreadByEveryRelease`), so a misplaced
        // KNOWN kind is still stored and shown red on the environment
        // overview — an operator learns about it there, from the plane that
        // wrote it. Splitting the two apart here would need a new rejection
        // reason on the heartbeat wire, whose vocabulary the control plane
        // pins in a closed enum, and only the control plane writes this
        // prefix (today: `pricing` alone), so the case needs a projection
        // bug or a hand-written key to occur at all.
        if parsed.scope == PrefixScope::Global && parsed.kind != "pricing" {
            tracing::warn!(
                key = %raw.key,
                kind = %parsed.kind,
                "rejecting etcd entry: the global prefix carries `pricing` documents only",
            );
            stats.unknown_kind += 1;
            stats.rejections.push(RejectedEntry::new(
                raw.key.clone(),
                RejectionKind::UnknownKind,
                format!(
                    "kind {:?} is not accepted under the global prefix, which carries \
                     `pricing` documents only",
                    parsed.kind
                ),
            ));
            continue;
        }

        match parsed.kind {
            "models" => {
                let row_kind = parsed.kind;
                if let Some(mut entry) = validate_and_parse::<Model>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_model_lenient,
                    &mut stats,
                ) {
                    // Known-but-kind-inapplicable knobs load stripped and
                    // report through the same partially-compatible channel
                    // as unknown fields — the strict write path rejects
                    // these shapes, stored rows must keep loading.
                    let stripped = entry.value.strip_kind_inapplicable();
                    if !stripped.is_empty() {
                        let fields: Vec<String> = stripped
                            .iter()
                            .map(|f| format!("inapplicable:{f}"))
                            .collect();
                        warn_partial_compat_deduped(&raw.key, row_kind, &fields);
                        // MERGE into this key's existing partial-compat
                        // row rather than pushing a second one: a row can
                        // carry BOTH unknown fields (pushed inside
                        // validate_and_parse) and inapplicable knobs, and
                        // the supervisor keys its retained report by etcd
                        // key — two rows for one key would drop one half
                        // (resync overwrites, watch takes the first).
                        merge_partial_compat_fields(&mut stats, &raw.key, row_kind, fields);
                    }
                    snapshot.models.insert(entry);
                }
            }
            "api_keys" => {
                if let Some(entry) = validate_and_parse::<ApiKey>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_apikey_lenient,
                    &mut stats,
                ) {
                    snapshot.apikeys.insert(entry);
                }
            }
            "provider_keys" => {
                if let Some(entry) = validate_and_parse::<ProviderKey>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_provider_key_lenient,
                    &mut stats,
                ) {
                    snapshot.provider_keys.insert(entry);
                }
            }
            "guardrails" => {
                if let Some(entry) = validate_and_parse::<Guardrail>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_guardrail_lenient,
                    &mut stats,
                ) {
                    snapshot.guardrails.insert(entry);
                }
            }
            "guardrail_attachments" => {
                if let Some(entry) = validate_and_parse::<GuardrailAttachment>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_guardrail_attachment_lenient,
                    &mut stats,
                ) {
                    snapshot.guardrail_attachments.insert(entry);
                }
            }
            "cache_policies" => {
                if let Some(entry) = validate_and_parse::<CachePolicy>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_cache_policy_lenient,
                    &mut stats,
                ) {
                    snapshot.cache_policies.insert(entry);
                }
            }
            "observability_exporters" => {
                if let Some(entry) = validate_and_parse::<ObservabilityExporter>(
                    &raw.key,
                    raw.revision,
                    parsed,
                    &value,
                    validate_observability_exporter_lenient,
                    &mut stats,
                ) {
                    snapshot.observability_exporters.insert(entry);
                }
            }
            "rate_limit_policies" => {
                // The condition-tree caps, operator×dimension matrix and
                // regex compilability are beyond the JSON Schema — the
                // semantic hook rejects such rows inside
                // `validate_and_parse`, BEFORE any accept accounting, so a
                // failing row is indistinguishable from a schema failure
                // everywhere downstream (`apply_put` gates success on
                // `stats.accepted`, partial-compat state is never
