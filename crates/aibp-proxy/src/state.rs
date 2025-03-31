//! Axum state shared across every proxy handler.
//!
//! `ProxyState` holds:
//! - the lock-free `SnapshotHandle<AibpSnapshot>` for looking up
//!   Models and ApiKeys on every request
//! - the `Hub` for resolving a `Provider` to the Bridge that serves it
//! - the per-key [`Limiter`] — queried before each upstream call and
//!   finalised after the response completes
//! - an `Arc<Metrics>` shared with the admin `/metrics` endpoint
//! - the [`CacheBackends`] consulted before bridge dispatch (None disables
//!   caching for that ProxyState; tests use this to keep the cache off
//!   the hot path when they don't care about it)
//! - the configured request-body size limit
//!
//! Cheap to clone: every field is either an `Arc` or a small Copy scalar.

use std::sync::atomic::{AtomicBool, Ordering};

use aibp_cache::{Cache, MemoryCache, MemorySemanticCache, SemanticCacheStore};
use aibp_core::models::CacheBackend;
use aibp_core::models::{LiveMcpServerIndex, LivePricingIndex};
use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AibpSnapshot, ProxyConfig};
use aibp_gateway::Hub;
use aibp_guardrails::LiveGuardrailIndex;
use aibp_obs::{ClientTypeClassifier, Metrics, OtlpHttpFanOut, UsageSink};
use aibp_ratelimit::Limiter;
use dashmap::DashSet;
use std::sync::Arc;

use crate::client_ip::ResolvedRealIp;
use crate::health::{HealthTracker, LivezState, ModelRuntimeStatusTracker};
use crate::routing::RoutingRegistry;

/// The cache instances a DP deployment has available, selected per
/// request by the matched `CachePolicy.backend` (#519 B.8).
///
/// The memory cache is always built (in-process, no config needed);
/// the redis cache exists iff the boot config carries `cache.redis`.
/// A policy that asks for `redis` on a deployment without one gets NO
/// caching for its requests (`cache_status = disabled`) — never a
/// silent fallback to node-local memory, which would lie about the
/// sharing semantics the operator picked.
/// The write-once home of the `backend: redis` semantic store.
///
/// A `OnceLock` rather than a swap cell because that is the whole
/// contract: the vector-search question is answered once, against the
/// first live connection, and the answer never changes for the life of
/// the process.
pub type SemanticRedisCell = std::sync::OnceLock<Arc<dyn SemanticCacheStore>>;

#[derive(Clone)]
pub struct CacheBackends {
    memory: Arc<dyn Cache>,
    redis: Option<Arc<dyn Cache>>,
    /// Semantic (L2) store for `backend: memory` policies. Always
    /// built — in-process, no config needed, zero cost until a policy
    /// with a `semantic` block matches a request.
    semantic_memory: Arc<dyn SemanticCacheStore>,
    /// Semantic (L2) store for `backend: redis` policies. Wired only
    /// when `cache.redis` is configured, is not cluster mode, AND the
    /// server passed the vector-search capability probe — so its absence
    /// here IS the degradation signal, and a policy that asks for
    /// semantic matching is told once and then served exact-only with no
    /// embedding call and no Redis round trip.
    ///
    /// Swappable because the probe can only run against a live
    /// connection, and `cache.redis` may be unreachable when the gateway
    /// starts: the answer is then not "no vector search" but "not asked
    /// yet", and the background attach fills it in when it gets there.
    /// It is written once, by that attach, and never cleared.
    semantic_redis: Arc<SemanticRedisCell>,
    /// Policy ids already warned about an unavailable redis backend,
    /// so the gate logs once per policy instead of once per request.
    redis_warned: Arc<DashSet<String>>,
    /// Policy ids already warned about the redis semantic layer being
    /// unavailable (same warn-once discipline as `redis_warned`). The
    /// line has to name both reasons the cell can be empty, because
    /// warn-once means it is never corrected: a store published by the
    /// background attach simply stops the gate reaching this branch.
    semantic_redis_warned: Arc<DashSet<String>>,
    /// Policy ids already warned about a stable semantic config error
    /// (missing / non-embedding `embedding_model`). The per-request
    /// metric keeps counting; only the log line is deduplicated.
    semantic_resolve_warned: Arc<DashSet<String>>,
    /// Set while the redis cache is failing, so the gate reports an
    /// outage once rather than once per request. Re-armed by the next
    /// success, so a second outage is reported again.
    ///
    /// A cache Redis can now be unreachable from boot and stay that way
    /// (the connection attaches in the background instead of the process
    /// exiting), and every cached-policy request produces both a read and
    /// a write failure — so an unthrottled line is two per request for as
    /// long as the outage lasts, which buries every other line in the
    /// log. How hard and how long it is failing is
    /// `aibp_redis_failures_total{operation}`; the log says that it
    /// started.
    ///
    /// Two latches, not one: the exact-KV and vector-search halves fail
    /// and recover independently, and only one of them costs an
    /// embedding call.
    exact_degraded: Arc<AtomicBool>,
    semantic_degraded: Arc<AtomicBool>,
}

impl CacheBackends {
    pub fn new(memory: Arc<dyn Cache>, redis: Option<Arc<dyn Cache>>) -> Self {
        Self {
            memory,
            redis,
            semantic_memory: Arc::new(MemorySemanticCache::new()),
            semantic_redis: Arc::new(SemanticRedisCell::new()),
            redis_warned: Arc::new(DashSet::new()),
            semantic_redis_warned: Arc::new(DashSet::new()),
            semantic_resolve_warned: Arc::new(DashSet::new()),
            exact_degraded: Arc::new(AtomicBool::new(false)),
            semantic_degraded: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Entries held by the in-process exact-match response cache.
    pub fn response_cache_entries(&self) -> u64 {
        self.memory.local_entry_count().unwrap_or(0)
    }

    /// Entries held by the in-process semantic cache.
    pub fn semantic_cache_entries(&self) -> u64 {
