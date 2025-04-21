//! Load-observability state for the data plane's configuration source.
//!
//! Answers one operator question — *did my configuration take effect, and
//! if not, why?* — for both load paths the gateway supports:
//!
//! - the **etcd** watch source (managed mode), and
//! - the standalone **file** source (`resources_file`).
//!
//! [`ConfigStatus`] is a cheap-to-clone shared handle the load paths update
//! as they observe and apply snapshots. It is read by the non-admin
//! metrics/status listener to serve `GET /status/config`, `GET /status/ready`,
//! and the `aibp_config_*` Prometheus series.
//!
//! The etcd supervisor and file source supply loader observations. Runtime
//! builders may add rejections for rows that passed the lenient loader but
//! could not materialise; those are retained independently so a subsequent
//! loader observation cannot erase a still-broken runtime row.
//!
//! ## Reported state
//!
//! [`ConfigState`] is server-derived from the last observed and applied
//! snapshots (see [`ConfigStatusInner::derive_state`]).
//!
//! ## Hash definition
//!
//! `source_hash` and `config_hash` are deterministic and reproducible by a
//! caller that knows what it wrote:
//!
//! - **etcd**: `sha256` over the entries, each rendered as
//!   `key '\0' canonical_json_value '\n'`, concatenated in ascending key
//!   order. `canonical_json_value` recursively sorts object keys and drops
//!   insignificant whitespace ([`canonical_json`]); a value that is not JSON
//!   is hashed as its raw bytes. `source_hash` covers every entry the DP has
//!   observed from etcd — full snapshots and live watch events alike,
//!   including rejected writes. `config_hash` covers the bytes each key
//!   actually *serves*: the observed bytes for accepted keys, the pinned
//!   last-known-good bytes for keys serving stale (#871, see
//!   `serving_stale_since` on `rejected[]`), and nothing for a rejected key
//!   with no last good. When everything is accepted the two hashes are
//!   equal; a rejection makes them diverge, with `rejected[]` (or, for a
//!   `kind` segment this build does not know, `unknown_kinds[]`) as the
//!   authoritative per-resource explanation. A row rejected later by a
//!   runtime builder is removed from the reported count and derives a stable
//!   effective hash from that loader hash plus the sorted rejected identities;
//!   this keeps the source/applied hashes divergent without retaining a second
//!   copy of every source document in the status handle.
//! - **file**: `sha256` over the raw file bytes. On a clean load the applied
//!   `config_hash` equals `source_hash` (the whole file is applied); on a
//!   rejected reload the applied hash stays at the last-good file's hash.

use chrono::{DateTime, SecondsFormat, Utc};
use ring::digest::{Context, SHA256};
use serde::Serialize;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::watch;

/// Maximum number of source + runtime rejection details retained for status
/// and heartbeat reporting. Aggregate counts and the runtime identity digest
/// still cover every rejection.
pub const MAX_CONFIG_REJECTIONS: usize = 256;

/// Maximum unknown-kind details retained, in its own budget so a newer
/// control plane's forward-compatible volume can never evict a real
/// rejection from [`MAX_CONFIG_REJECTIONS`] — a single new resource kind
/// can account for one row per model in the environment.
pub const MAX_CONFIG_UNKNOWN_KINDS: usize = 256;

/// The loader's `RejectionKind::UnknownKind` rendered snake_case: the key
/// named a `kind` segment this build does not know.
///
/// This is forward compatibility, not a load failure. Under the supported
/// upgrade order the control plane upgrades first, and a new resource kind
/// is a free change — every gateway in the field then reports the key as an
/// unknown kind until it is upgraded, while serving, readiness and later
/// configuration updates are unaffected. Such rows are therefore reported
/// apart from real rejections: `unknown_kinds[]` rather than `rejected[]`,
/// their own gauge rather than `aibp_config_rejected_resources`, and they
/// never flip `last_reload.successful` (issue #1207). What does NOT change
/// is the heartbeat: [`ConfigStatus::rejection_snapshots`] keeps reporting
/// them to the control plane, which filters them by this same reason.
const UNKNOWN_KIND_ERROR_KIND: &str = "unknown_kind";

const MAX_REJECTION_ERROR_CHARS: usize = 256;

/// Which source the data plane reads configuration from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    Etcd,
    File,
}

impl SourceKind {
    fn is_etcd(self) -> bool {
        matches!(self, SourceKind::Etcd)
    }
}

/// Server-derived configuration state reported by `GET /status/config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigState {
    /// Applied config matches the latest observed snapshot and nothing was
    /// rejected. Rows of a kind this build does not know are reported in
    /// `unknown_kinds[]` and do not disturb this state (issue #1207).
    Synced,
    /// Applied config is serving, but the latest snapshot carried entries the
    /// gateway rejected.
    Degraded,
    /// The latest observed snapshot was wholly rejected; the gateway is
    /// serving the last-good snapshot (or nothing usable from the latest).
    OutOfSync,
    /// A valid configuration was applied but it holds zero resources.
    Empty,
    /// No valid configuration has ever been applied this boot.
    NeverLoaded,
}

/// Coarse reason bucket for `aibp_config_reload_failures_total{reason}`.
///
/// Deliberately low-cardinality — the per-resource detail lives in
/// `rejected[]`, this is the aggregate "why did a reload not fully succeed".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReloadReason {
    /// The source could not be fetched (etcd unreachable, file unreadable).
    Fetch,
    /// The source was fetched but could not be parsed (non-JSON value, bad
    /// YAML).
    Parse,
    /// The source parsed but a resource failed schema / shape / reference
    /// validation.
    Validate,
}

impl ReloadReason {
    pub fn as_str(self) -> &'static str {
        match self {
            ReloadReason::Fetch => "fetch",
            ReloadReason::Parse => "parse",
            ReloadReason::Validate => "validate",
        }
    }

    /// Map a rejected entry's `last_error_kind` (the loader's `RejectionKind`
    /// rendered snake_case, or a file classification) to a coarse reason.
    ///
    /// `non_json` is the only source-format ("parse") kind; every other
    /// resource-level rejection is a shape/identity ("validate") failure.
    pub fn from_error_kind(last_error_kind: &str) -> Self {
        match last_error_kind {
            "non_json" => ReloadReason::Parse,
            _ => ReloadReason::Validate,
        }
    }
}

/// A resource the gateway rejected, as reported on the wire. Field names
/// match the control plane's `rejected_resources` surface so an operator sees
/// the same vocabulary on both planes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RejectedResource {
    /// Plural resource kind (`models`, `provider_keys`, …); empty when the
    /// source identifier could not be parsed into `kind`/`id`.
    pub resource_kind: String,
    /// Resource id; empty when unparseable.
    pub resource_id: String,
    /// Snake-case failure kind: `bad_key | non_json | schema_failed |
    /// parse_failed` for etcd; a file classification otherwise. `unknown_kind`
    /// is deliberately absent — those rows are reported in
    /// [`ConfigStatusView::unknown_kinds`] instead, and reach the control
    /// plane through [`ConfigRejectionSnapshot`], which does carry them.
    pub last_error_kind: String,
    /// Human-readable error message. Schema-validation messages are
    /// credential-masked at the schema layer (instance values redacted before
    /// they reach this buffer); parse / decode / key messages are positional
    /// and carry no instance values.
    pub last_error: String,
    /// RFC3339 UTC timestamp the rejection was first observed this boot.
    pub first_seen_at: String,
    /// RFC3339 UTC timestamp the rejection was most recently observed.
    pub last_seen_at: String,
    /// RFC3339 UTC timestamp since when this resource has been serving its
    /// last known good value instead of the rejected bytes (issue #871).
    /// Absent when nothing is serving for this resource — the row either
    /// never loaded successfully or its retention was dropped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_stale_since: Option<String>,
    /// Seconds elapsed since `serving_stale_since`, recomputed on every
    /// read so the staleness age is reported every cycle. Absent together
    /// with `serving_stale_since`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_stale_age_seconds: Option<u64>,
}

/// One resource whose `kind` segment this build does not know, as reported
/// on the wire under `unknown_kinds[]`. Not a rejection: nothing an operator
/// can fix, and nothing that means the last reload failed — see
/// [`UNKNOWN_KIND_ERROR_KIND`].
///
/// Deliberately narrower than [`RejectedResource`]: `last_error_kind` is
/// implied by the field, and `serving_stale_since` can never apply because a
/// kind this build does not know has never had a value that served.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UnknownKindResource {
    /// Plural resource kind as written in the key (`pricing`, …).
    pub resource_kind: String,
    /// Resource id; empty when the key was unparseable.
    pub resource_id: String,
    /// Human-readable explanation from the load path.
    pub last_error: String,
    /// RFC3339 UTC timestamp the row was first observed this boot.
    pub first_seen_at: String,
    /// RFC3339 UTC timestamp the row was most recently observed.
    pub last_seen_at: String,
}

/// One rejected entry handed to [`ConfigStatus`] by a load path. `identity`
/// (the etcd key or file scope) is the stable merge key used to preserve
/// `first_seen_at` across reloads; it is never serialized.
#[derive(Debug, Clone)]
pub struct IncomingRejection {
    pub identity: String,
    pub resource_kind: String,
    pub resource_id: String,
    pub last_error_kind: String,
    pub last_error: String,
    pub seen_at: DateTime<Utc>,
    /// When set, the resource is still serving its last known good value
    /// (pinned before this rejection) and this is the instant that stale
    /// serving began (#871). `None` means nothing serves for this row.
    pub serving_stale_since: Option<DateTime<Utc>>,
}

/// A retained rejection snapshot for consumers outside the status HTTP
/// surface, notably the managed-mode heartbeat.
///
/// `key` is the load path's stable identity. Loader rejections use the source
/// key; runtime builders use a synthetic, stable identity for the row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigRejectionSnapshot {
    pub key: String,
    pub kind: String,
    pub error: String,
    pub timestamp_unix_secs: u64,
    pub stale_serving_since_unix_secs: Option<u64>,
}

/// One partially compatible observation, aggregated per (kind, field):
/// `count` resources of `resource_kind` are currently served with `field`
/// ignored because this gateway version does not know it — a field the
/// control plane added after this build, or one this build retired after
/// the control plane; the two are indistinguishable from here (issue
/// #871, AIBP-Cloud#1435). Shown next to
/// `rejected[]` on `GET /status/config` so a matching `config_hash` can
/// never silently hide that enforcement differs from the stored
/// documents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PartialCompatResource {
    /// Plural resource kind (`api_keys`, `provider_keys`, …).
    pub resource_kind: String,
    /// Dotted path of the ignored field inside the document, with array
    /// indices normalized to `[]` (e.g. `routing.targets[].priority`).
    pub field: String,
    /// Number of served resources of this kind carrying this field.
    pub count: usize,
}

/// A configuration digest, computed the first time something reports it.
///
/// Hashing is proportional to the whole configuration, not to the change
/// that triggered the apply, so a gateway under a stream of small writes
/// spends most of an apply re-digesting rows nothing touched — 44% of the
/// apply thread's CPU at 53k api_keys and 14 writes a second. Nothing on
/// the request path reads a digest: it reaches `GET /status/config`, the
/// `aibp_config_hash_info` series and the heartbeat, all of which run at
/// their own cadence and are happy to pay for it there. So an apply hands
/// over the *means* to compute the digest and the identity of the bytes it
/// would cover, and the first reader after that apply computes it once.
///
/// `version` identifies those bytes: two values with the same `version`
/// digest the same input, which is what lets [`ConfigStatus`] decide
/// whether the applied configuration changed without resolving either
/// side. It is NOT a digest and never reaches the wire.
///
/// Resolution runs on a background-priority thread ([`crate::run_demoted`])
/// because it is the same whole-configuration work an apply was demoted
/// for; a caller inside an async runtime must therefore reach it from a
/// blocking context.
#[derive(Clone)]
pub struct LazyHash {
    version: u64,
    inner: Arc<LazyHashInner>,
}

struct LazyHashInner {
    compute: Box<dyn Fn() -> String + Send + Sync>,
    value: OnceLock<String>,
}

impl LazyHash {
    /// A digest that will be computed by `compute` on first report.
    ///
    /// `version` must change whenever the bytes `compute` would digest
    /// change. The converse is owed only as far as the producer can give
    /// it without digesting them: `apply_seq` keys on this, so a version
    /// that moves where the digest would not costs an extra advance,
    /// while one that fails to move loses an apply entirely.
    pub fn deferred(version: u64, compute: impl Fn() -> String + Send + Sync + 'static) -> Self {
        Self {
            version,
            inner: Arc::new(LazyHashInner {
                compute: Box::new(compute),
                value: OnceLock::new(),
            }),
        }
    }

    /// The same digest under a different identity.
    ///
    /// Two surfaces can report one digest and still disagree about when
    /// it counts as having changed — the observed configuration and the
    /// served one are the same bytes until something is rejected. This
    /// shares the value, so reporting both costs one computation.
    pub fn rekeyed(&self, version: u64) -> Self {
        Self {
            version,
            inner: Arc::clone(&self.inner),
        }
    }

    /// A digest already in hand — the file source, where hashing is one
    /// pass over bytes already read, and tests.
    pub fn ready(value: impl Into<String>) -> Self {
        let value = value.into();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        value.hash(&mut hasher);
        let version = hasher.finish();
        let cell = OnceLock::new();
        let _ = cell.set(value);
        Self {
            version,
            inner: Arc::new(LazyHashInner {
                compute: Box::new(|| unreachable!("a ready digest is never computed")),
                value: cell,
            }),
        }
    }

    /// Identity of the bytes this digest covers.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The digest, computed once per [`LazyHash`] and shared by every
    /// later reader of the same one.
    pub fn get(&self) -> String {
        if let Some(value) = self.inner.value.get() {
            return value.clone();
        }
        self.inner
            .value
            .get_or_init(|| crate::run_demoted("config-hash", || (self.inner.compute)()))
            .clone()
    }
}

/// The applied digest as the status handle holds it: the served-bytes
/// digest, plus the identities of rows a runtime builder rejected folded
/// over it.
///
/// It exists so a reader can take it out from under the status lock and
/// resolve it outside: `/readyz`, every configuration apply and the
/// heartbeat take that lock, and the digest underneath is computed on a
/// background-priority thread that a saturated core may keep waiting.
#[derive(Debug, Clone)]
struct EffectiveHash {
    base: LazyHash,
    runtime_rejections: Option<String>,
}

impl EffectiveHash {
    fn get(&self) -> String {
        let base = self.base.get();
        let Some(identity_hash) = self.runtime_rejections.as_ref() else {
            return base;
        };
        let mut hasher = Context::new(&SHA256);
        hasher.update(b"aibp-runtime-filtered-v1\0");
        hasher.update(base.as_bytes());
        hasher.update(&[0u8]);
        hasher.update(identity_hash.as_bytes());
        hex(hasher.finish().as_ref())
    }
}

impl<T: Into<String>> From<T> for LazyHash {
    fn from(value: T) -> Self {
        Self::ready(value)
    }
}

impl std::fmt::Debug for LazyHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyHash")
            .field("version", &self.version)
            .field("resolved", &self.inner.value.get())
            .finish()
    }
}

/// The result of a snapshot the gateway actually applied (served).
#[derive(Debug, Clone)]
pub struct AppliedSnapshot {
    /// Hash of the accepted (served) entry set.
    pub config_hash: LazyHash,
    /// etcd revision the applied snapshot reflects; `None` in file mode.
    pub revision: Option<i64>,
    /// Per-kind counts of served resources.
    pub resource_counts: BTreeMap<String, usize>,
}

/// A completed load observation handed to [`ConfigStatus::record_load`].
#[derive(Debug, Clone)]
pub struct LoadObservation {
    /// Hash of the full raw snapshot observed from the source.
    pub source_hash: LazyHash,
    /// etcd revision the observed snapshot reflects; `None` in file mode.
    pub observed_revision: Option<i64>,
    /// The applied snapshot, when this load produced/kept a served snapshot.
    /// `None` only when a reload was wholly rejected and the last-good
    /// snapshot is retained (file reload failure) — the caller then sets
    /// [`Self::wholly_rejected`].
    pub applied: Option<AppliedSnapshot>,
    /// Rejected entries observed in this snapshot.
    pub rejected: Vec<IncomingRejection>,
    /// Partially compatible observations for the served snapshot,
    /// aggregated per (kind, field). Replaces the previous set wholesale.
    pub partially_compatible: Vec<PartialCompatResource>,
    /// Served resources per kind that carry at least one ignored field.
    /// Row-based (a resource with two unknown fields counts once), for
    /// the `aibp_config_partially_compatible_resources` gauge.
    pub partially_compatible_rows_by_kind: BTreeMap<String, usize>,
    /// Served resources per kind whose latest source bytes are rejected
    /// and whose last known good value serves instead (#871), for the
    /// `aibp_config_stale_served_resources` gauge. The per-resource
    /// detail (which row, since when) rides on `rejected[]`.
    pub stale_served_rows_by_kind: BTreeMap<String, usize>,
    /// Whether this load counts as a config reload for
    /// `aibp_config_reloads_total` (full (re)syncs and file loads do;
    /// incremental etcd events do not).
    pub is_reload: bool,
    /// True when the latest observed snapshot was rejected as a whole and the
    /// gateway kept serving a previous snapshot (file reload failure).
    pub wholly_rejected: bool,
}

/// Cheap-to-clone shared handle to the config load state.
#[derive(Debug, Clone)]
pub struct ConfigStatus {
    inner: Arc<Mutex<ConfigStatusInner>>,
    /// Level-triggered mirror of `inner.ever_applied`, so the boot path can
    /// *await* the first apply instead of polling [`Self::is_ready`].
    /// A `watch` rather than a `Notify` deliberately: a waiter that arrives
    /// after the first apply resolves immediately instead of hanging on a
    /// notification that already fired.
    ever_applied_tx: Arc<watch::Sender<bool>>,
}

#[derive(Debug)]
struct RetainedRejection {
    resource_kind: String,
    resource_id: String,
    last_error_kind: String,
    last_error: String,
    first_seen_at: DateTime<Utc>,
    last_seen_at: DateTime<Utc>,
    serving_stale_since: Option<DateTime<Utc>>,
}

#[derive(Debug)]
struct ConfigStatusInner {
    source_kind: SourceKind,

    // Observed (latest raw snapshot seen from the source).
    connected: bool,
    observed_revision: Option<i64>,
    source_hash: Option<LazyHash>,
    observed_at: Option<DateTime<Utc>>,

    // Applied (last snapshot actually served).
    ever_applied: bool,
    config_hash: Option<LazyHash>,
    applied_revision: Option<i64>,
    applied_at: Option<DateTime<Utc>>,
    apply_seq: u64,
    resource_counts: BTreeMap<String, usize>,

    // Latest observed snapshot rejected as a whole (last-good retained).
    latest_wholly_rejected: bool,

    // Reload signals.
    last_reload_successful: bool,
    last_reload_at: Option<DateTime<Utc>>,
    last_reload_success_at: Option<DateTime<Utc>>,

    // Sticky failure (until next boot).
    last_failure: Option<StickyFailure>,

    // Retained rejections, keyed by source identity to keep first_seen stable.
    rejected: BTreeMap<String, RetainedRejection>,
    rejected_counts: BTreeMap<String, usize>,

    // Rows whose `kind` segment this build does not know, kept apart from
    // the rejections above on both budget and classification
    // (UNKNOWN_KIND_ERROR_KIND). Same identity keying, same replace-wholesale
    // lifecycle as `rejected`.
    unknown_kind: BTreeMap<String, RetainedRejection>,
    unknown_kind_counts: BTreeMap<String, usize>,

    // Rows accepted by the loader but rejected by a runtime builder. Kept
    // separate because `record_load` replaces only the loader's observation;
    // a watch event unrelated to the broken row must not clear its signal.
    build_rejected: BTreeMap<String, RetainedRejection>,
    build_rejected_counts: BTreeMap<String, usize>,
    build_rejected_identity_hash: Option<String>,

    // Partially compatible observations for the served snapshot (#871).
    // Replaced wholesale on every load; the load paths own the retention.
    partially_compatible: Vec<PartialCompatResource>,
    partially_compatible_rows_by_kind: BTreeMap<String, usize>,

