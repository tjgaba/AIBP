//! On-disk snapshot cache for offline resilience.
//!
//! Goal (prd-09 §9.7.2): the DP keeps serving `/v1/chat/completions`
//! from the last known etcd contents when the control plane is
//! unreachable — including across full container restarts.
//!
//! Approach:
//!
//! - The supervisor calls [`SnapshotCache::store`] after each
//!   successful apply (resync, put, delete). The on-disk file is the
//!   serialised list of [`RawEntry`] that produced the current
//!   in-memory snapshot, plus the etcd revision they came from.
//! - At boot, the supervisor calls [`SnapshotCache::load`] before
//!   touching etcd. If the file exists and parses, the entries are
//!   handed to `apply_resync` and the proxy starts serving traffic
//!   immediately. The first successful etcd `load_all` then
//!   overwrites the cache with fresh state.
//! - If etcd never comes back, the cached snapshot keeps serving
//!   forever — the DP is degraded (no new models / keys appear) but
//!   not down.
//!
//! Atomicity: `store` writes to `<path>.tmp` first, fsyncs, then
//! renames over the destination. A torn write never corrupts the
//! committed file. Disabled when [`SnapshotCache::disabled`] is used
//! (the default unless `managed.snapshot_cache_enabled` is true).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::sync::Mutex;

use crate::provider::RawEntry;
use crate::supervisor::StaleServing;

/// File-format version. Bumped whenever the wire shape of [`CachedFile`]
/// changes incompatibly so old DPs ignore future caches instead of
/// crashing on a stale-format upgrade. The `stale` section added for
/// #871 is additive (defaulted on read, ignored by older DPs), so it
/// stays at 1.
const FORMAT_VERSION: u32 = 1;

/// Owned, sync-or-async-safe snapshot cache. Cheap to clone — internally
/// holds an `Arc<Inner>` that serialises writes through a `Mutex`.
#[derive(Clone)]
pub struct SnapshotCache {
    inner: Arc<Inner>,
}

struct Inner {
    /// Some(path) → enabled; None → no-op.
    path: Option<PathBuf>,
    /// Hands out [`WriteTicket`]s in the order snapshots are captured.
    next_ticket: AtomicU64,
    /// Serialise concurrent writes so the tmp-file rename dance can't
    /// race with itself, and carry the ticket of the last committed write
    /// so they also commit in capture order. Reads are unguarded — they
    /// go through OS caches and the rename is atomic.
    ///
    /// Applies spawn independent tasks, so a later capture may acquire
    /// the lock first. Never let a late earlier capture replace it — not
    /// even at the same revision: a delete flushes at the current
    /// revision floor, so two captures can share a revision and differ
    /// in content. Zero until the first write; tickets start at one.
    write_lock: Mutex<u64>,
}

/// The position of one captured snapshot in apply order. Taken where the
/// snapshot is captured, not where it is written, because the write runs
/// on a task of its own and may reach the lock out of order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WriteTicket(u64);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedFile {
    version: u32,
    revision: i64,
    entries: Vec<CachedEntry>,
    /// Last-known-good values pinned for keys whose current bytes (in
    /// `entries`) are rejected (#871). Restored before the boot resync so
    /// stale-serving rows survive a restart. Defaulted so pre-#871 cache
    /// files keep loading.
    #[serde(default)]
    stale: Vec<CachedStaleEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedEntry {
    key: String,
    /// Base64 because etcd values are byte arrays — typically JSON, but
    /// the cache must round-trip whatever the supervisor saw.
    value_b64: String,
    revision: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedStaleEntry {
    key: String,
    /// Base64 of the pinned last-known-good value bytes.
    value_b64: String,
    /// Revision the pinned value was accepted at.
    revision: i64,
    /// Unix seconds when stale serving began — persisted so the reported
    /// staleness age stays continuous across restarts.
    since_unix_secs: u64,
}

/// The parsed contents of a cache file: the raw entry set, the revision
/// it reflects, and the pinned last-known-good values (#871).
#[derive(Debug, Clone)]
pub struct CachedSnapshot {
    pub entries: Vec<RawEntry>,
    pub revision: i64,
    pub stale: Vec<StaleServing>,
}

impl SnapshotCache {
    /// Construct a cache backed by `path`. The file is created on the
    /// first successful [`Self::store`]; missing path on [`Self::load`]
    /// is treated as "no cache yet".
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            inner: Arc::new(Inner {
                path: Some(path.into()),
                next_ticket: AtomicU64::new(0),
                write_lock: Mutex::new(0),
            }),
        }
    }

    /// No-op cache. Returned when persistence is disabled (e.g. when
    /// `managed.snapshot_cache_path` is empty). [`Self::load`] always
    /// returns `None` and [`Self::store`] is a quiet success.
    pub fn disabled() -> Self {
        Self {
            inner: Arc::new(Inner {
                path: None,
                next_ticket: AtomicU64::new(0),
                write_lock: Mutex::new(0),
            }),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.inner.path.is_some()
    }

    /// Read the cached snapshot, or `None` if no usable file exists.
    /// "Usable" means: the file is present, parses as JSON, declares a
    /// recognised [`FORMAT_VERSION`], and every entry's value decodes.
    /// Anything else is logged and treated as cache-miss so a corrupt
    /// file can never wedge the DP.
    pub fn load(&self) -> Option<CachedSnapshot> {
        let path = self.inner.path.as_ref()?;
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => {
                tracing::warn!(error = %e, path = %path.display(), "snapshot cache read failed");
                return None;
            }
        };
        let cached: CachedFile = match serde_json::from_slice(&bytes) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, path = %path.display(), "snapshot cache parse failed; ignoring");
                return None;
            }
        };
        if cached.version != FORMAT_VERSION {
            tracing::warn!(
                got = cached.version,
                want = FORMAT_VERSION,
                "snapshot cache format mismatch; ignoring",
            );
            return None;
