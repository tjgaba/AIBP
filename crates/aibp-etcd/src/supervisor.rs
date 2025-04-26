//! Watch supervisor — the single long-running task that owns the
//! [`ConfigProvider`] and keeps an [`AibpSnapshot`] current in a
//! [`SnapshotHandle`].
//!
//! Responsibilities (spec §2):
//! 1. Initial `load_all` + publish first snapshot
//! 2. Open a watch stream from the load revision
//! 3. Apply Put/Delete events incrementally on top of the current
//!    snapshot (building a *new* snapshot each time so reads stay
//!    lock-free)
//! 4. On compaction or stream error, full-reload + resync
//! 5. Reconnect with exponential backoff (1→60s) on transport failure
//!
//! The apply step is *copy-on-write* per batch: we clone the current
//! snapshot into a new one, mutate, and `store` it. That keeps the
//! read path reading a fully-formed `Arc<Snapshot>` the whole time.

use aibp_core::config_status::{
    hash_record, hash_records, AppliedSnapshot, ConfigStatus, IncomingRejection, LazyHash,
    LoadObservation, PartialCompatResource, SourceKind,
};
use aibp_core::snapshot::SnapshotHandle;
use aibp_core::AibpSnapshot;
use chrono::{DateTime, Utc};
use futures::StreamExt;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::task::JoinHandle;

use crate::backoff::ExpBackoff;
use crate::key::{PrefixScope, PrefixSet, WatchedPrefix};
use crate::loader::{
    self, BuildStats, PartialCompatEntry, PartialCompatRow, RejectedEntry, RejectionKind,
};
use crate::provider::{ConfigProvider, ProviderError, RawEntry, WatchEvent};
use crate::snapshot_cache::{encode_entry, encode_stale, SnapshotCache};
use std::sync::atomic::AtomicBool;

/// Cheap clonable handle for the watch supervisor's freshness state —
/// the etcd revision the snapshot reflects, and how long ago the
/// supervisor last applied an event. Read by `/admin/v1/health` so
/// operators can tell at a glance whether the gateway is serving from
/// a frozen snapshot (etcd partition or watch supervisor wedged) vs
/// from a live config stream. See issue #114. Also read by the managed-
/// mode heartbeat, which reports the revision as `applied_revision` so
/// cp-api can compare it against the kine revision of its own writes
/// (#519 B.3).
///
/// The previous health endpoint only reported per-model upstream
/// connectivity; it was silent on the gateway's own freshness, so a
/// dead etcd watch could go unnoticed for hours while the proxy kept
/// serving the last-known config.
#[derive(Debug, Default, Clone)]
pub struct WatchStatus {
    inner: Arc<WatchStatusInner>,
}

#[derive(Debug)]
struct WatchStatusInner {
    /// Highest revision the supervisor has applied to its snapshot.
    /// Atomically updated on every load_once / apply_put / apply_delete /
    /// apply_resync. Zero before first apply.
    revision: AtomicI64,
    /// Wall-clock instant of the most recent apply. `None` means the
    /// supervisor has not yet completed its first cycle — boot state.
    /// `Mutex<Option<Instant>>` over `parking_lot` would be marginally
    /// cheaper, but std::sync::Mutex is uncontended here (one writer,
    /// multiple readers) so the overhead is irrelevant.
    last_apply_at: Mutex<Option<Instant>>,
}

impl Default for WatchStatusInner {
    fn default() -> Self {
        Self {
            revision: AtomicI64::new(0),
            last_apply_at: Mutex::new(None),
        }
    }
}

impl WatchStatus {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that the supervisor just applied an event at `revision`.
    /// `revision` is the etcd revision the resulting snapshot reflects;
    /// caller stamps the highest revision it's seen so concurrent /
    /// out-of-order updates don't downgrade the published view.
    pub(crate) fn record_apply(&self, revision: i64) {
        let prev = self.inner.revision.load(Ordering::Relaxed);
        if revision > prev {
            self.inner.revision.store(revision, Ordering::Relaxed);
        }
        *self.inner.last_apply_at.lock().unwrap() = Some(Instant::now());
    }

    /// [`Self::record_apply`] for a completed READ, which knows the exact
    /// point its result is consistent as of and therefore ASSIGNS rather
    /// than raising.
    ///
    /// A read of several prefixes can land below what the resync just
    /// stamped from the entry set — a row in the later-read prefix may
    /// have been written after the earlier prefix was read, while a write
    /// to the earlier prefix in that interval is missing from the union
    /// altogether. Keeping the higher number would go on claiming a write
    /// the gateway has not seen.
    pub(crate) fn record_read(&self, revision: i64) {
        self.inner.revision.store(revision, Ordering::Relaxed);
        *self.inner.last_apply_at.lock().unwrap() = Some(Instant::now());
    }

    /// Snapshot the current freshness state. Returns the revision and
    /// the age (wall-clock duration since last apply); `None` for age
    /// means the supervisor has not yet successfully completed a cycle.
    pub fn snapshot(&self) -> WatchStatusSnapshot {
        let revision = self.inner.revision.load(Ordering::Relaxed);
        let last_apply_age = self
            .inner
            .last_apply_at
            .lock()
            .unwrap()
            .map(|t| t.elapsed());
        WatchStatusSnapshot {
            revision,
            last_apply_age,
        }
    }
}

/// Point-in-time read of [`WatchStatus`].
#[derive(Debug, Clone, Copy)]
pub struct WatchStatusSnapshot {
    /// Highest etcd revision currently reflected in the snapshot. Zero
    /// before first apply.
    pub revision: i64,
    /// How long ago the supervisor last applied an event. `None` means
    /// no apply has happened yet (boot, or DP started in disconnected
    /// mode without a usable snapshot cache).
    pub last_apply_age: Option<Duration>,
}

/// Maximum rejected entries the supervisor retains in memory. The
/// heartbeat path drains and re-fills this on each tick, but if the
/// CP is unreachable for a while we don't want to leak unbounded
/// memory. Newest rejection wins on overflow (drops the oldest).
const MAX_RETAINED_REJECTIONS: usize = 256;

/// Maximum unknown-kind rows the supervisor retains, counted against its
/// own budget rather than [`MAX_RETAINED_REJECTIONS`] (#1207) — the same
/// reasoning as [`MAX_RETAINED_PARTIAL_ROWS`] below.
///
/// An unknown kind is forward compatibility: a newer control plane can
/// project a kind this build predates for every model in the environment,
/// which is hundreds of rows arriving at once. Sharing one budget lets that
/// volume evict the rejections an operator can actually fix — silently,
/// because those rows then reach neither `/status/config` nor the heartbeat,
/// and since #1207 the unknown kinds left behind no longer flip
/// `last_reload_successful` to show that something was dropped.
const MAX_RETAINED_UNKNOWN_KINDS: usize = 256;

/// Maximum partially-compatible rows the supervisor retains, in its own
/// buffer so YELLOW volume can never evict RED entries from the rejection
/// buffer above (#871). Bounded by the number of config rows in practice;
/// past the cap new rows are still logged by the loader but drop out of
/// the aggregated report, with a WARN so the truncation is never silent.
const MAX_RETAINED_PARTIAL_ROWS: usize = 1024;

/// How long shutdown waits for an in-flight snapshot-cache write to
/// reach disk before abandoning it.
///
/// Sized as a backstop against a wedged disk, not as a budget: the write
/// is one local file and completes in milliseconds on any healthy one.
/// Deliberately not configurable — an operator has nothing to trade off
/// here, and a knob would only offer a way to make shutdown hang longer.
const CACHE_WRITE_DRAIN: Duration = Duration::from_secs(5);

/// The pause before re-entering the cycle after a graceful stream end
/// (compaction, a server-initiated close), so reconnecting never spins.
const GRACEFUL_RECONNECT_DELAY: Duration = Duration::from_millis(100);

/// One key whose latest etcd bytes are rejected while its last
/// successfully loaded value keeps serving (#871, xDS-NACK style).
/// `entry` pins the last-known-good raw document with the revision it
/// was accepted at; `since_unix_secs` is the instant stale serving began
/// (the first rejected replacement observed for the key), reported as
/// the staleness age and persisted in the snapshot cache so the age
/// stays continuous across restarts.
///
/// Deliberately uncapped, unlike the rejection and partial-compat
/// buffers: dropping an entry here would take a served resource offline,
/// not truncate a report. The map is bounded by the number of rows that
/// ever loaded successfully — a subset of the served snapshot, which is
/// itself uncapped.
#[derive(Debug, Clone)]
pub struct StaleServing {
    pub entry: RawEntry,
    pub since_unix_secs: u64,
    cache_record: OnceLock<Arc<[u8]>>,
}

impl StaleServing {
    pub(crate) fn new(entry: RawEntry, since_unix_secs: u64) -> Self {
        Self {
            entry,
            since_unix_secs,
            cache_record: OnceLock::new(),
        }
    }

    fn cache_record(&self) -> Arc<[u8]> {
        self.cache_record.get_or_init(|| encode_stale(self)).clone()
    }
}

impl PartialEq for StaleServing {
    fn eq(&self, other: &Self) -> bool {
        self.entry == other.entry && self.since_unix_secs == other.since_unix_secs
    }
}

impl Eq for StaleServing {}

/// One observed etcd entry plus the bytes it contributes to the config
/// digests, computed once when the entry is stored.
#[derive(Debug, Clone)]
struct StateEntry {
    entry: RawEntry,
    /// [`aibp_core::config_status::hash_record`] of `entry`. A pure
    /// function of `(key, value)`, so it is valid for exactly as long as
    /// this map holds these bytes.
    record: Arc<[u8]>,
    /// What this key contributed to the SERVED set at the last status
    /// publication: its own record when accepted, the pinned
    /// last-known-good record while it serves stale, and nothing while
    /// it is rejected with no last good. Compared against what it would
    /// contribute now to decide whether an apply changed anything a
    /// client can see.
    served: Option<Arc<[u8]>>,
    cache_record: OnceLock<Arc<[u8]>>,
}

impl StateEntry {
    fn new(entry: RawEntry) -> Self {
        let record: Arc<[u8]> = hash_record(&entry.key, &entry.value).into();
        Self {
            entry,
            record,
            served: None,
            cache_record: OnceLock::new(),
        }
    }

    fn cache_record(&self) -> Arc<[u8]> {
        self.cache_record
            .get_or_init(|| encode_entry(&self.entry))
            .clone()
    }
}

#[derive(Default)]
struct ObservedState {
    entries: BTreeMap<String, StateEntry>,
    /// Identity of `entries`: advanced by every change to them, and by
    /// nothing else. Lets a reader decide whether the OBSERVED
    /// configuration moved without digesting it — see
    /// [`aibp_core::LazyHash`]. It must never restart, so the entry map
    /// is reconciled in place rather than replaced.
    version: u64,
    /// The same, for what the gateway actually SERVES. The two differ
    /// exactly when something is rejected: a write that fails to load
    /// moves `version` and leaves this alone, because the last known
    /// good keeps serving. `apply_seq` is built on this one, which is
    /// why it may not advance on unchanged content.
    served_version: u64,
    /// Keys whose record changed since the last publication, against
    /// what each of them served at it. The only keys whose served bytes
    /// can have moved — so deciding costs the size of the change, not of
    /// the configuration. A removed key keeps its last served record
    /// here, so a delete and a re-put of identical bytes inside one
    /// batch reads as no change at all.
    pending: HashMap<String, Option<Arc<[u8]>>>,
    /// Keys that were rejected or serving stale at the last publication.
    /// A key can leave that set without being written to — the rejection
    /// buffer is capped — and its served bytes change when it does.
    filtered: HashSet<String>,
}

impl ObservedState {
    /// Remember what `key` served before this change, once per key per
    /// publication: the FIRST value wins, so several changes to one key
    /// inside a batch are still compared against what it served before
    /// the batch.
    fn remember_served(&mut self, key: &str, served: Option<Arc<[u8]>>) {
        if !self.pending.contains_key(key) {
            self.pending.insert(key.to_owned(), served);
        }
    }

    fn insert(&mut self, entry: RawEntry) {
        let mut row = StateEntry::new(entry);
        let key = row.entry.key.clone();
        match self.entries.get(&key) {
            // The same canonical bytes under a new revision: nothing
            // observed changed, so neither identity moves and the
            // recorded served value carries over.
            Some(old) if old.record == row.record => {
                row.served = old.served.clone();
            }
            old => {
                let served = old.and_then(|old| old.served.clone());
                self.remember_served(&key, served);
                self.version = self.version.wrapping_add(1);
            }
        }
        self.entries.insert(key, row);
    }

    fn remove(&mut self, key: &str) -> Option<StateEntry> {
        let removed = self.entries.remove(key);
        if let Some(row) = &removed {
            self.remember_served(key, row.served.clone());
            self.version = self.version.wrapping_add(1);
        }
        removed
    }

    /// Settle what each changed key serves now, and say whether any of
    /// it moved. Called once per publication, with the rejections and
    /// stale pins that publication reports.
    fn publish_served(
        &mut self,
        rejected: &HashSet<&str>,
        stale: &HashMap<String, StaleServing>,
    ) -> u64 {
        let filtered: HashSet<String> = rejected
            .iter()
            .map(|key| (*key).to_owned())
            .chain(stale.keys().cloned())
            .collect();
        // A key whose rejected/stale status moved serves different bytes
        // even if nothing wrote to it.
        let candidates: Vec<String> = self
            .pending
            .keys()
            .cloned()
            .chain(self.filtered.symmetric_difference(&filtered).cloned())
            .collect();
        let mut moved = false;
        for key in candidates {
            let now = served_record(&key, &self.entries, rejected, stale);
            let before = match self.pending.get(&key) {
                Some(before) => before.clone(),
                None => self.entries.get(&key).and_then(|row| row.served.clone()),
            };
            if now != before {
                moved = true;
            }
            if let Some(row) = self.entries.get_mut(&key) {
                row.served = now;
            }
        }
        self.pending.clear();
        self.filtered = filtered;
        if moved {
            self.served_version = self.served_version.wrapping_add(1);
        }
        self.served_version
    }

    /// The bytes the observed digest covers, in key order — taken at
    /// apply time so the digest computed from it later describes the
    /// state that was applied, not whatever the map has since become.
    /// Each record is already computed and shared, so this is a list of
    /// pointers, not a copy of the configuration.
    fn records(&self) -> Vec<Arc<[u8]>> {
        self.entries
            .values()
            .map(|row| row.record.clone())
            .collect()
    }

    /// As [`Self::records`], keyed — what the served-set filter needs.
    fn records_by_key(&self) -> Vec<(String, Arc<[u8]>)> {
        self.entries
            .iter()
            .map(|(key, row)| (key.clone(), row.record.clone()))
            .collect()
    }
}

/// What one key contributes to the served set right now. The same three
/// rules [`served_records`] walks, for a single key.
fn served_record(
    key: &str,
    entries: &BTreeMap<String, StateEntry>,
    rejected: &HashSet<&str>,
    stale: &HashMap<String, StaleServing>,
) -> Option<Arc<[u8]>> {
    if let Some(pinned) = stale.get(key) {
        return Some(hash_record(&pinned.entry.key, &pinned.entry.value).into());
    }
    if rejected.contains(key) {
        return None;
    }
    entries.get(key).map(|row| row.record.clone())
}

/// One supervisor instance. Consumers call [`Supervisor::run`] once and
/// drop the returned handle on shutdown.
pub struct Supervisor<P: ConfigProvider> {
    /// One source per watched prefix: the environment's, and — in a
    /// managed deployment — the shared `<base>/global/` catalog. Each is
    /// range-read and watched separately; all of them land in the ONE
    /// snapshot this supervisor publishes, so a request never sees half
    /// a configuration.
    sources: Vec<PrefixSource<P>>,
    /// The same prefixes, in the form key parsing resolves against.
    prefixes: PrefixSet,
    handle: SnapshotHandle<AibpSnapshot>,

    // Cached records and SHA-256 prefixes share the authoritative entry
    // map's lock, so status publication cannot reuse a prefix invalidated
    // by a concurrent Put/Delete/resync. Disk snapshot encoding is lazy.
    state: Mutex<ObservedState>,
    /// How many times the observed digest was actually computed — the
    /// thing an apply must not do.
    #[cfg(test)]
    hashed: Arc<std::sync::atomic::AtomicUsize>,
    revision: Mutex<i64>,
    cache: SnapshotCache,

    /// Freshness signal exposed to /admin/v1/health. Updated on every
    /// successful apply path (load_once / apply_put / apply_delete /
    /// apply_resync). `Clone` produces a cheap read handle for the
    /// admin handler.
    status: WatchStatus,

    /// Load-observability signal exposed on the metrics/status listener
    /// (`/status/config`, `/status/ready`, `aibp_config_*` series).
    /// Recomputed from `state` / `rejections` / the published snapshot after
    /// every apply so operators can answer "did my config take effect".
    config_status: ConfigStatus,

    /// Most recent loader rejections, capped at
    /// [`MAX_RETAINED_REJECTIONS`] — with unknown-kind rows counted
    /// against [`MAX_RETAINED_UNKNOWN_KINDS`] instead, so neither class
    /// can evict the other (#1207). Read by the heartbeat path so the
    /// CP can surface "your DP rejected these resources" in the
    /// dashboard. Newest at the back; on overflow the oldest entries
    /// of the overflowing class are dropped — see issue #115. The
    /// buffer is replaced (not
    /// appended-to) on every load_once / apply_resync because those
    /// re-process the full entry set; apply_put / apply_delete append
    /// per-event because they only see one row.
    rejections: Mutex<Vec<RejectedEntry>>,

    /// Rows currently served with unknown fields ignored (partially
    /// compatible, #871), keyed by etcd key so incremental watch events
    /// merge cleanly: a Put replaces (or clears) the key's entry, a
    /// Delete removes it, a resync replaces the map wholesale. Reported
    /// aggregated per (kind, field) on `/status/config` and the
    /// heartbeat. Separate from `rejections` by design — see
    /// [`MAX_RETAINED_PARTIAL_ROWS`].
    partial_compat: Mutex<HashMap<String, PartialCompatRow>>,

    /// Last-known-good state, keyed by etcd key: exactly the keys whose
    /// latest etcd bytes are rejected while a previously accepted value
    /// keeps serving (#871). A rejected put pins the serving bytes here;
    /// a successful put or a delete removes the key; a resync drops keys
    /// that now load or left etcd and re-injects the rest into the fresh
    /// snapshot. Persisted via [`SnapshotCache`] so retention survives
    /// restarts. Independent of the capped `rejections` buffer — buffer
    /// overflow must never take a served resource offline.
    ///
    /// Locking: never held together with another supervisor lock; every
    /// user snapshots or mutates it in its own scope.
    stale_serving: Mutex<HashMap<String, StaleServing>>,

    // JoinHandles for in-flight `flush_cache` writes. [`Self::run`]
    // drains them before returning so a gateway stopped shortly after an
    // apply comes back with a persisted snapshot rather than none. WHICH
    // apply is decided by the write ticket `flush_cache` takes at capture:
    // a write that reaches the file after a later capture is dropped.
    // Tests use
    // [`Self::await_pending_cache_writes`] to order against a write
    // without relying on a wall-clock sleep, which proved flaky on slow
    // CI runners. Kept to the writes actually in flight: `flush_cache`
    // drops finished handles as it pushes, so a long-lived gateway does
    // not accumulate one per apply.
    pending_writes: Mutex<Vec<JoinHandle<()>>>,

    /// Where the cost of each apply goes. `None` in tests and embedders
    /// that never wired one — see [`ApplyObserver`].
    apply_observer: Option<Arc<ApplyObserver>>,
}

/// One watched prefix and the provider that reads it.
struct PrefixSource<P: ConfigProvider> {
    prefix: WatchedPrefix,
    provider: Arc<P>,
    /// Set once the tolerated refusal below has been logged, cleared the
    /// next time the prefix reads successfully — so an old control plane
    /// produces one WARN, not one per reconnect.
    refusal_logged: AtomicBool,
}

impl<P: ConfigProvider> PrefixSource<P> {
    /// Whether this prefix may be treated as empty when etcd answers
    /// `err`, instead of failing the cycle.
    ///
    /// Only the shared catalog, and only for a refusal. A control plane
    /// older than the catalog denies reads outside the environment's own
    /// prefix, and a gateway that failed its cycle over that would serve
    /// nothing at all rather than serve without prices. Every other
    /// error, and every error on the environment prefix, is handled as
    /// before: the cycle fails and the backoff loop retries.
    ///
    /// A refusal that is really about credentials cannot hide here — it
    /// refuses the environment prefix too, which is not tolerated.
    fn tolerates(&self, err: &ProviderError) -> bool {
        self.prefix.scope == PrefixScope::Global && matches!(err, ProviderError::Rejected(_))
    }

    fn log_refusal(&self, err: &ProviderError) {
        if self.refusal_logged.swap(true, Ordering::Relaxed) {
            return;
        }
        tracing::warn!(
            prefix = %self.prefix.prefix,
            error = %err,
            "etcd refused the shared pricing catalog; keeping the prices last read from it, \
             or serving without prices if it was never read — a model with `pricing_key` and \
             no catalog entry falls back to its inline `cost` until the control plane grants \
             read access to this prefix",
        );
    }

    fn clear_refusal(&self) {
        self.refusal_logged.store(false, Ordering::Relaxed);
    }
}

impl<P: ConfigProvider> Supervisor<P> {
    /// Construct without on-disk persistence. Equivalent to
    /// [`Self::with_cache(provider, prefix, SnapshotCache::disabled())`].
    pub fn new(provider: Arc<P>, prefix: impl Into<String>) -> Self {
        Self::with_cache(provider, prefix, SnapshotCache::disabled())
    }

    /// Construct with a snapshot cache. After every successful
    /// resync / put / delete the supervisor flushes the current entry
    /// set to the cache so a restart that can't reach etcd still has
    /// configuration to serve from.
    ///
    /// Watches the environment prefix alone. Use [`Self::with_sources`]
    /// to add the shared catalog.
    pub fn with_cache(provider: Arc<P>, prefix: impl Into<String>, cache: SnapshotCache) -> Self {
        Self::with_sources(vec![(WatchedPrefix::environment(prefix), provider)], cache)
    }

    /// Construct over several prefixes, each with its own provider.
    ///
    /// All of them feed ONE snapshot and one revision floor: the applied
    /// revision is the MINIMUM across prefixes, because sequential reads
    /// make the union consistent only as far as the earliest of them (see
    /// [`PrefixLoad::applied_revision`]), and readiness waits for every
    /// prefix's initial range read (a tolerated refusal on the shared
    /// catalog counts as read-and-kept — see [`PrefixSource::tolerates`]).
    pub fn with_sources(mut sources: Vec<(WatchedPrefix, Arc<P>)>, cache: SnapshotCache) -> Self {
        // Environment prefixes are read FIRST, and that ordering is load
        // bearing rather than cosmetic: [`PrefixSource::tolerates`] is
        // only safe because credentials etcd genuinely refuses are
        // refused for the environment prefix too, and that refusal has
        // to be the one that surfaces. Reading the tolerant prefix first
        // would let a wrong password come back as a tolerated catalog
        // refusal followed by a second, redundant failure.
        sources.sort_by_key(|(p, _)| match p.scope {
            PrefixScope::Environment => 0,
            PrefixScope::Global => 1,
        });
        let prefixes = PrefixSet::new(sources.iter().map(|(p, _)| p.clone()).collect());
        let sources = sources
            .into_iter()
            .map(|(prefix, provider)| PrefixSource {
                prefix,
                provider,
                refusal_logged: AtomicBool::new(false),
            })
            .collect();
        Self {
            sources,
            prefixes,
            handle: SnapshotHandle::new(AibpSnapshot::new()),
            state: Mutex::new(ObservedState::default()),
            #[cfg(test)]
            hashed: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            revision: Mutex::new(0),
            cache,
            status: WatchStatus::new(),
            config_status: ConfigStatus::new(SourceKind::Etcd),
            rejections: Mutex::new(Vec::new()),
            partial_compat: Mutex::new(HashMap::new()),
            stale_serving: Mutex::new(HashMap::new()),
            pending_writes: Mutex::new(Vec::new()),
            apply_observer: None,
        }
    }

    /// Report the cost of every apply to `observer`.
    pub fn with_apply_observer(mut self, observer: Arc<ApplyObserver>) -> Self {
        self.apply_observer = Some(observer);
        self
    }

    fn apply_observer(&self) -> Option<&ApplyObserver> {
        self.apply_observer.as_deref()
    }

    /// Cheap clonable handle to the supervisor's freshness state.
    /// Read by /admin/v1/health to surface "etcd watch alive" /
    /// "snapshot age" metrics. See [`WatchStatus`].
    pub fn watch_status(&self) -> WatchStatus {
        self.status.clone()
    }

    /// Cheap clonable handle to the load-observability state. Read by the
    /// metrics/status listener to serve `/status/config`, `/status/ready`,
    /// and the `aibp_config_*` series.
    pub fn config_status(&self) -> ConfigStatus {
        self.config_status.clone()
    }

    /// Recompute the load-observability view from the supervisor's
    /// authoritative in-memory state (the raw entry map, the retained
    /// rejection buffer, the published snapshot, and the revision floor) and
    /// publish it to [`Self::config_status`]. Idempotent: safe to call after
    /// every apply. `is_reload` counts a config reload for
    /// `aibp_config_reloads_total` — set only on full (re)syncs, not on
    /// incremental watch events.
    fn sync_config_status(&self, is_reload: bool) {
        // Snapshot the stale-serving state first, in its own lock scope
        // (see the `stale_serving` field docs for the locking rule).
        let stale: HashMap<String, StaleServing> = self.stale_serving.lock().unwrap().clone();
        let source_hash;
        let config_hash;
        let rejected: Vec<IncomingRejection>;
        {
            let mut state = self.state.lock().unwrap();
            let rejections = self.rejections.lock().unwrap();
            let version = state.version;
            // Every observed write, including a rejected one, contributes
            // to the source hash. Unchanged prefixes keep their SHA state.
            //
            // Not computed here: the digest is proportional to the whole
            // configuration rather than to this apply, and an apply is
            // not what reports it — see [`LazyHash`]. What IS taken here
            // is the list of records it covers, so the digest a reader
            // gets later describes this apply and not a batch that
            // landed while it was reading.
            source_hash = {
                let records = state.records();
                #[cfg(test)]
                let hashed = Arc::clone(&self.hashed);
                LazyHash::deferred(version, move || {
                    #[cfg(test)]
                    hashed.fetch_add(1, Ordering::Relaxed);
                    hash_records(&records)
                })
            };
            let rejected_keys: HashSet<&str> = rejections.iter().map(|r| r.key.as_str()).collect();
            // Settle what each changed key serves, and take the identity
            // of the served set from it. `apply_seq` keys on this, and
            // must not advance on unchanged content: an apply whose
            // writes were all rejected, or whose puts carry the bytes
            // that already serve, moves nothing a client can see.
            let served = state.publish_served(&rejected_keys, &stale);
            // config_hash covers the bytes each key ACTUALLY serves: the
            // observed etcd bytes for accepted keys, the pinned last-known-
            // good bytes for stale-serving keys (#871), and nothing for a
            // rejected key with no last good (it doesn't serve). The stale
            // map — not the capped rejection buffer — decides which keys
            // substitute, so buffer overflow can never flip a served key's
            // hash contribution to the rejected bytes.
            //
            // With nothing rejected and nothing pinned the filter admits
            // every key and the chain adds none, so the two digests are
            // over the identical record sequence — the overwhelmingly
            // common case. Same value, computed once, under the two
            // identities the two surfaces report changes by.
            config_hash = if rejected_keys.is_empty() && stale.is_empty() {
                source_hash.rekeyed(served)
            } else {
                let records = state.records_by_key();
                let stale = stale.clone();
                #[cfg(test)]
                let hashed = Arc::clone(&self.hashed);
                let rejected_keys: HashSet<String> =
                    rejected_keys.iter().map(|key| (*key).to_owned()).collect();
                LazyHash::deferred(served, move || {
                    #[cfg(test)]
                    hashed.fetch_add(1, Ordering::Relaxed);
                    let keys: HashSet<&str> = rejected_keys.iter().map(String::as_str).collect();
                    hash_records(served_records(&records, &keys, &stale))
                })
            };
            rejected = rejections
                .iter()
                .map(|r| self.map_rejection(r, &stale))
                .collect();
        }
        let revision = *self.revision.lock().unwrap();
        let resource_counts = resource_counts(&self.handle.load());
        let (partially_compatible, partially_compatible_rows_by_kind) =
            self.partial_compat_observation();
        let mut stale_served_rows_by_kind: BTreeMap<String, usize> = BTreeMap::new();
        for key_str in stale.keys() {
            if let Ok(parsed) = self.prefixes.resolve(key_str) {
                *stale_served_rows_by_kind
                    .entry(parsed.kind.to_string())
                    .or_insert(0) += 1;
            }
        }

        self.config_status.record_load(LoadObservation {
            source_hash,
            observed_revision: Some(revision),
            applied: Some(AppliedSnapshot {
                config_hash,
                revision: Some(revision),
                resource_counts,
            }),
            rejected,
            partially_compatible,
            partially_compatible_rows_by_kind,
            stale_served_rows_by_kind,
            is_reload,
            // etcd always publishes the accepted subset (even an empty one);
            // it never retains a previous snapshot wholesale, so a wholly-
            // rejected resync is captured by the empty accepted set instead.
            wholly_rejected: false,
        });
    }

    /// Map a loader [`RejectedEntry`] to the source-agnostic wire shape. The
    /// key is split into `<kind>/<id>` via [`key::parse`]; an unparseable key
    /// (the `bad_key` path) reports empty kind/id, mirroring the control
    /// plane's rejected-resources surface. `stale` joins in the instant the
    /// key began serving its last known good value, if it is (#871).
    fn map_rejection(
        &self,
        r: &RejectedEntry,
        stale: &HashMap<String, StaleServing>,
    ) -> IncomingRejection {
        let (kind, id) = match self.prefixes.resolve(&r.key) {
            Ok(parsed) => (parsed.kind.to_string(), parsed.id.to_string()),
            Err(_) => (String::new(), String::new()),
        };
        IncomingRejection {
            identity: r.key.clone(),
            resource_kind: kind,
            resource_id: id,
            last_error_kind: r.kind.as_str().to_string(),
            last_error: r.error.clone(),
            seen_at: DateTime::from_timestamp(r.timestamp_unix_secs as i64, 0)
                .unwrap_or_else(Utc::now),
            serving_stale_since: stale
                .get(&r.key)
                .and_then(|s| DateTime::from_timestamp(s.since_unix_secs as i64, 0)),
        }
    }

    /// Snapshot of the most recent loader rejections (capped), with the
    /// stale-serving instant joined in per key (#871). Used by the
    /// heartbeat path to forward "DP rejected these resources" to
    /// cp-api. Returns a clone so the caller doesn't hold the lock
    /// across the heartbeat HTTP call.
    pub fn recent_rejections(&self) -> Vec<RejectedEntry> {
        let stale: HashMap<String, u64> = {
            let guard = self.stale_serving.lock().unwrap();
            guard
                .iter()
                .map(|(k, s)| (k.clone(), s.since_unix_secs))
                .collect()
        };
        let mut out = self.rejections.lock().unwrap().clone();
        for r in &mut out {
            r.stale_serving_since_unix_secs = stale.get(&r.key).copied();
        }
        out
    }

    /// Replace the retained rejection buffer wholesale. Called by the
    /// resync paths (load_once / apply_resync) which re-process every
    /// entry — old per-key rejections are no longer accurate.
    fn set_rejections(&self, mut new: Vec<RejectedEntry>) {
        trim_rejections_per_class(&mut new);
        *self.rejections.lock().unwrap() = new;
    }

    /// Append one rejection from a per-event apply path (apply_put).
    /// Drops the oldest on overflow. Existing entries for the same
    /// key are replaced so heartbeat reports the latest error once.
    fn push_rejection(&self, r: RejectedEntry) {
        let mut guard = self.rejections.lock().unwrap();
        guard.retain(|existing| existing.key != r.key);
        // Per-class budget: a burst of unknown-kind puts from a newer
        // control plane must not push out a rejection an operator can fix.
        let forward_compat = is_unknown_kind(&r);
        let cap = rejection_cap(forward_compat);
        if guard
            .iter()
            .filter(|e| is_unknown_kind(e) == forward_compat)
            .count()
            >= cap
        {
            if let Some(oldest) = guard
                .iter()
                .position(|e| is_unknown_kind(e) == forward_compat)
            {
                guard.remove(oldest);
            }
        }
        guard.push(r);
    }

    /// Remove retained rejection signal for a key that was either
    /// successfully applied or deleted.
    fn remove_rejection_for_key(&self, key: &str) -> bool {
        let mut guard = self.rejections.lock().unwrap();
        let before = guard.len();
        guard.retain(|existing| existing.key != key);
        guard.len() != before
    }

    /// Aggregated partially-compatible observations for the currently
    /// served snapshot: one entry per (kind, field) with the number of
    /// rows carrying it, sorted. Read by the heartbeat path (cloned, no
    /// lock held across the HTTP call).
    pub fn recent_partial_compat(&self) -> Vec<PartialCompatEntry> {
        let guard = self.partial_compat.lock().unwrap();
        let rows: Vec<PartialCompatRow> = guard.values().cloned().collect();
        drop(guard);
        loader::aggregate_partial_compat(&rows)
    }

    /// Replace the retained partially-compatible state wholesale. Called
    /// by the resync paths, which re-process every entry.
    fn set_partial_rows(&self, rows: Vec<PartialCompatRow>) {
        let mut guard = self.partial_compat.lock().unwrap();
        guard.clear();
        for row in rows {
            if guard.len() >= MAX_RETAINED_PARTIAL_ROWS {
                tracing::warn!(
                    cap = MAX_RETAINED_PARTIAL_ROWS,
                    "partially-compatible rows exceed the retention cap; \
                     the aggregated report is truncated"
                );
                break;
            }
            guard.insert(row.key.clone(), row);
        }
    }

    /// Merge one apply_put outcome into the retained partially-compatible
    /// state: the row's new unknown-field set replaces its previous one,
    /// and a row that now matches exactly clears its entry.
    fn update_partial_row(&self, key: &str, row: Option<PartialCompatRow>) {
        let mut guard = self.partial_compat.lock().unwrap();
        match row {
            Some(row) => {
                if !guard.contains_key(key) && guard.len() >= MAX_RETAINED_PARTIAL_ROWS {
                    tracing::warn!(
                        key = %key,
                        cap = MAX_RETAINED_PARTIAL_ROWS,
                        "partially-compatible rows exceed the retention cap; \
                         this row is served but missing from the aggregated report"
                    );
                    return;
                }
                guard.insert(key.to_string(), row);
            }
            None => {
                guard.remove(key);
            }
        }
    }

    /// The retained partially-compatible state in the two wire shapes
    /// [`LoadObservation`] carries: the per-(kind, field) aggregate and
    /// the per-kind row counts.
    fn partial_compat_observation(&self) -> (Vec<PartialCompatResource>, BTreeMap<String, usize>) {
        let guard = self.partial_compat.lock().unwrap();
        let rows: Vec<PartialCompatRow> = guard.values().cloned().collect();
        drop(guard);
        let aggregated = loader::aggregate_partial_compat(&rows)
            .into_iter()
            .map(|e| PartialCompatResource {
                resource_kind: e.kind,
                field: e.field,
                count: e.count,
            })
            .collect();
        let mut rows_by_kind: BTreeMap<String, usize> = BTreeMap::new();
        for row in &rows {
            *rows_by_kind.entry(row.kind.clone()).or_insert(0) += 1;
        }
        (aggregated, rows_by_kind)
    }

    /// Drain the JoinHandles for any in-flight cache writes spawned
    /// by [`Self::flush_cache`] and await them, without a bound.
    ///
    /// [`Self::run`] calls this through [`Self::drain_pending_cache_writes`],
    /// which supplies the shutdown bound. Tests call it directly to order
    /// deterministically against the disk read that follows.
    async fn await_pending_cache_writes(&self) {
        let handles: Vec<JoinHandle<()>> = {
            let mut pending = self.pending_writes.lock().unwrap();
            std::mem::take(&mut *pending)
        };
        for handle in handles {
            // A write that panicked is its own bug, surfaced separately;
            // there is nothing useful to do about it here.
            let _ = handle.await;
        }
    }

    /// Shutdown drain: give any cache write still in flight up to
    /// [`CACHE_WRITE_DRAIN`] to reach disk, then give up.
    ///
    /// [`Self::flush_cache`] spawns the write detached so the apply path
    /// stays sync, so a gateway stopped shortly after an apply used to
    /// exit with that write unfinished and come back without its
    /// last-known-good snapshot — which since the proxy listener started
    /// gating on a first applied configuration means it refuses to bind
    /// at all until it reaches etcd, where it previously bound and served
    /// 401s.
    ///
    /// Bounded because shutdown must not be able to hang on a stuck disk.
    /// The bound is fixed rather than configurable: it is a backstop on a
    /// local file write, not a tuning knob.
    ///
    /// Expiry abandons the WAIT, not the write: dropping a `JoinHandle`
    /// detaches its task rather than cancelling it, so a write that was
    /// merely slow can still commit before the process exits. That is
    /// left alone deliberately — the supervisor loop has stopped, so no
    /// fresher state exists to lose the race to, and
    /// [`SnapshotCache::store`] renames a fsynced temporary over the
    /// destination, so a late write commits whole or not at all. Which
    /// apply ends up on disk is therefore unknown at this point, and the
    /// warning says so rather than promising one.
    async fn drain_pending_cache_writes(&self) {
        if tokio::time::timeout(CACHE_WRITE_DRAIN, self.await_pending_cache_writes())
            .await
            .is_err()
        {
            tracing::warn!(
                bound_ms = CACHE_WRITE_DRAIN.as_millis() as u64,
                "snapshot-cache write did not finish inside the shutdown drain; \
                 no longer waiting for it. It is abandoned rather than cancelled, \
                 so the on-disk cache ends up at one of the recent applies — \
                 never partway between them",
            );
        }
    }

    /// Try to seed the snapshot from the on-disk cache. Called once at
    /// boot before the etcd cycle starts so the proxy can serve traffic
    /// from cached config even if etcd is briefly unreachable.
    /// No-op when the cache is disabled or the file is missing /
    /// unparseable.
    pub fn restore_from_cache(&self) {
        let Some(cached) = self.cache.load() else {
            return;
        };
        // Seed the stale-serving state BEFORE the resync so keys whose
        // cached bytes are rejected recover their pinned last-known-good
        // values (#871) — apply_resync then re-validates each seed and
        // drops any whose key now loads cleanly or left the entry set.
        {
            let mut stale = self.stale_serving.lock().unwrap();
            stale.clear();
            for s in cached.stale {
                stale.insert(s.entry.key.clone(), s);
            }
        }
        let stats = self.apply_resync(&cached.entries);
        // Track the last cached revision so the first live cycle's
        // resync reflects the right "from where" in logs. We don't
        // try to use it as the watch start revision — the etcd server
        // may have compacted past it; load_all + watch from latest is
        // always safer.
        *self.revision.lock().unwrap() = cached.revision;
        // Reflect the cached revision on the status view (apply_resync above
        // synced with the entry-max revision).
        self.sync_config_status(false);
        tracing::info!(
            accepted = stats.accepted,
            revision = cached.revision,
            "snapshot restored from on-disk cache (offline-resilient boot)",
        );
    }

    /// Clone of the public snapshot handle. Axum state / request handlers
    /// hold this; calls to `.load()` are cheap atomic reads.
    pub fn handle(&self) -> SnapshotHandle<AibpSnapshot> {
        self.handle.clone()
    }

    /// Run one full reload + watch cycle and publish the resulting
    /// snapshot. Returns the stats from the build for observability.
    /// Stops after the first watch error — the outer [`Self::run`] loop
    /// decides whether to backoff and retry.
    ///
    /// # Panics
    ///
    /// On a multithread Tokio runtime, configuration work uses in-place
    /// blocking and cannot run directly in a [`tokio::task::LocalSet`].
    /// Local callers must use [`tokio::spawn`] for this future instead of
    /// `spawn_local`. Current-thread runtimes keep applying inline.
    pub async fn load_once(&self) -> Result<BuildStats, ProviderError> {
        let load = self.load_all_prefixes().await?;
        let revision = load.applied_revision();
        let (stats, _) = config_work(self.apply_observer(), "full", load.entries.len(), || {
            let stats = self.apply_resync_at(&load.entries, Some(revision));
            // Preserve the range read's consistent-as-of revision.
            self.record_read_revision(revision);
            stats
        });
        tracing::info!(
            accepted = stats.accepted,
            rejected = stats.schema_rejected + stats.parse_rejected,
            revision,
            "initial snapshot built",
        );
        Ok(stats)
    }

    /// Range-read every watched prefix and return the union of their
    /// entries, plus the revision each one's own read was consistent as of.
    ///
    /// The reads run in sequence, so the union as a whole is consistent
    /// only as far as the EARLIEST of them — see
    /// [`PrefixLoad::applied_revision`].
    async fn load_all_prefixes(&self) -> Result<PrefixLoad, ProviderError> {
        // Deduplicated by key, because the prefixes can nest: when the
        // gateway has no `env_id` the environment prefix is the bare base
        // and `<base>/global/` sits inside it, so both range reads return
        // the catalog's rows. The snapshot and the observed-state map are
        // both keyed and would absorb the repeat, but the BuildStats are
        // not — `accepted` and the per-field partially-compatible row
        // counts are sums, and those numbers are reported.
        let mut all: BTreeMap<String, RawEntry> = BTreeMap::new();
        // Per source, and not just the maximum: each prefix's watch has
        // to start from the revision ITS OWN range read was consistent
        // as of. The reads run in sequence, so a later prefix reports a
        // higher revision, and starting an earlier prefix's watch there
        // would skip every write to it in between — absent from that
        // read and never delivered to that watch.
        let mut revisions: Vec<Option<i64>> = Vec::with_capacity(self.sources.len());
        // Retention (below) runs in a second pass so it can see the WHOLE
        // read, not just the prefixes that came before the refusal.
        let mut read_ok: Vec<&str> = Vec::new();
        let mut refused: Vec<&PrefixSource<P>> = Vec::new();
        for source in &self.sources {
            match source.provider.load_all().await {
                Ok((entries, rev)) => {
                    source.clear_refusal();
                    read_ok.push(&source.prefix.prefix);
                    for entry in entries {
                        match all.entry(entry.key.clone()) {
                            std::collections::btree_map::Entry::Occupied(mut slot) => {
                                // Two reads of one key are two points in
