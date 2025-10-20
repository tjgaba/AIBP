//! Lock-free configuration snapshot.
//!
//! The data plane holds an `ArcSwap<Arc<Snapshot>>`. Reads are a single atomic
//! load — no mutex, no RCU dance in user code. Writes build a fresh snapshot
//! off the etcd watch thread and atomically replace the pointer (spec §2:
//! "no mutex on the read path, atomic replace on write").
//!
//! A [`Snapshot`] holds a [`ResourceTable<T>`] per entity kind. Each table
//! provides:
//! - O(1) `get_by_id` via a primary `DashMap<id, Arc<ResourceEntry<T>>>`
//! - O(1) `get_by_name` via a secondary `DashMap<name, id>` index
//! - `len()` / `iter()` for listing
//!
//! Concrete Snapshot shape (which tables it holds) lives closer to the
//! business types in `models::AibpSnapshot`. This crate provides the
//! primitive only.

mod reclaim;

use crate::resource::{Resource, ResourceEntry};
use arc_swap::ArcSwap;
use dashmap::DashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Retired configuration snapshots still held by an in-flight reader and
/// so not yet freed.
pub fn pending_reclaim() -> usize {
    reclaim::pending()
}

/// Process-wide source of [`ResourceTable::generation`] stamps.
///
/// One counter for every table of every snapshot, so a stamp is unique
/// across kinds and across rebuilds. That is what lets a derived cache
/// compare two generations for equality and conclude "same rows": a
/// table rebuilt from scratch (resync, cache restore) takes fresh stamps
/// rather than replaying the previous snapshot's, so it can never
/// coincide with the value a cache is holding.
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Per-kind table with primary id-index and secondary name-index.
///
/// Both indices point at the same `Arc<ResourceEntry<T>>` so there is no
/// duplicate storage — the name map just holds ids.
#[derive(Debug)]
pub struct ResourceTable<T: Resource> {
    // Index strings are immutable and shared across copy-on-write snapshots.
    by_id: DashMap<Arc<str>, Arc<ResourceEntry<T>>>,
    by_name: DashMap<Arc<str>, Arc<str>>,
    /// Cached entry count, maintained by [`ResourceTable::insert`] /
    /// [`ResourceTable::remove`]. DashMap's own `len()` / `is_empty()`
    /// visit every shard (a CAS pair per shard), so per-request
    /// emptiness checks on the hot path go through this counter
    /// instead — one relaxed load, O(1) regardless of shard count.
    count: AtomicUsize,
    /// Stamp bumped on every mutation of THIS table and carried across
    /// [`Clone`]. See [`ResourceTable::generation`].
    generation: AtomicU64,
}

/// Manual impl: the atomics are not `Clone`. The count is re-seeded
/// from the cloned map's length, which the etcd watch supervisor's
/// clone-then-mutate update cycle relies on being exact. The generation
/// is COPIED, not re-stamped: a clone holds the same rows, so a cache
/// keyed on it must not be invalidated by the copy-on-write cycle that
/// publishes an unrelated table's change.
impl<T: Resource> Clone for ResourceTable<T> {
    fn clone(&self) -> Self {
        let by_id = self.by_id.clone();
        let count = AtomicUsize::new(by_id.len());
        Self {
            by_id,
            by_name: self.by_name.clone(),
            count,
            generation: AtomicU64::new(self.generation.load(Ordering::Acquire)),
        }
    }
}

impl<T: Resource> Default for ResourceTable<T> {
    fn default() -> Self {
        Self {
            by_id: DashMap::new(),
            by_name: DashMap::new(),
            count: AtomicUsize::new(0),
            // Empty and never mutated: an unconfigured kind keeps
            // generation 0 forever, so two empty tables compare equal
            // and no consumer rebuilds anything for them.
            generation: AtomicU64::new(0),
        }
    }
}

impl<T: Resource> ResourceTable<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Invalidation key for anything DERIVED from this table's rows.
    ///
    /// Monotonic and unique process-wide: it changes whenever this table
    /// is mutated and is carried unchanged across [`Clone`], so a cache
    /// that keys on it rebuilds when — and only when — the rows it reads
    /// actually changed.
    ///
    /// **Key derived caches on this, never on
    /// [`SnapshotHandle::version`].** The snapshot version moves on every
    /// published write of any kind, so keying on it makes an API-key edit
