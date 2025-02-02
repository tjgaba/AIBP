//! Redis-backed semantic (embedding-similarity) store — the shared
//! counterpart of [`crate::MemorySemanticCache`], for `backend: redis`
//! policies. Requires a Redis server with the vector-search query
//! engine (Redis 8+; earlier versions need the search module). The
//! server bootstrap probes support once ([`RedisSemanticCache::probe`])
//! and only wires this store when the probe passes, so the per-request
//! path never re-checks capability.
//!
//! Layout per `(policy, generation, dims)`:
//! - one vector index `<prefix>:idx:<policy>:<gen>:<dims>` over HASH
//!   documents with prefix `<prefix>:doc:<policy>:<gen>:<dims>:`;
//! - one HASH document per exact wording, keyed by the exact-layer
//!   fingerprint — a refresh of the same wording overwrites in place
//!   (the upsert contract), and every document carries its own TTL, so
//!   growth is TTL-bounded and `max_entries` is intentionally ignored
//!   (see the trait docs).
//!
//! Purge / embedding-model changes rotate the index identity: a new
//! `(generation, dims)` gets a fresh index, and the previous one is
//! dropped (documents included) the next time this instance touches the
//! policy. Replicas that never touch it again leave only expired
//! documents plus an empty index definition behind.
//!
//! The candidate partition (`scope_fp`) is stored as a TAG field. TAG
//! values tokenize on punctuation, so the raw fingerprint string (which
//! contains `:` separators) is hashed to a plain hex token first.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use aibp_core::RedisConnConfig;
use aibp_gateway::ChatResponse;
use aibp_obs::metrics::Metrics;
use aibp_redis::RedisConn;
use async_trait::async_trait;
use dashmap::DashMap;

use crate::cache::CacheError;
use crate::semantic::{SemanticCacheStore, SemanticHit};

/// Default key/index namespace. Distinct from the exact cache's
/// `aibp:cache` so `FT` index prefixes never overlap plain keys.
pub const DEFAULT_PREFIX: &str = "aibp:semcache";

/// One ensured index identity for a policy. A mismatch on either field
/// rotates the index (drop old, create new).
struct EnsuredIndex {
    generation: u32,
    dims: usize,
    index: String,
}

pub struct RedisSemanticCache {
    conn: RedisConn,
    prefix: String,
    /// Per-policy memo of the index this instance has ensured, so the
    /// hot path pays one `DashMap` read instead of an `FT.CREATE`
    /// round-trip per request.
    ensured: DashMap<String, EnsuredIndex>,
    /// Prometheus handle for `aibp_redis_failures_total`. A failed
    /// lookup degrades to an ordinary miss, so without this a broken
    /// vector store looks exactly like a cache nobody is hitting.
    metrics: Option<Metrics>,
}

impl std::fmt::Debug for RedisSemanticCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedisSemanticCache")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

/// Which kind of answer a failed `FT._LIST` is.
///
/// An I/O error — a command timeout, a dropped connection, the
/// connection layer's cool-off — says nothing about whether the server
/// has the search module. Everything else is the server replying, which
/// on this command means it does not know it.
fn classify_probe_error(e: &redis::RedisError) -> ProbeOutcome {
    if e.is_io_error() {
        ProbeOutcome::Inconclusive(CacheError::Backend(format!(
            "vector-search probe did not complete (cache.redis unreachable \
             or too slow; this does not mean the server lacks vector search): {e}"
        )))
    } else {
        ProbeOutcome::Unsupported(CacheError::Backend(format!(
            "vector search unsupported (requires Redis 8+ or the search module): {e}"
        )))
    }
}

/// What a vector-search probe learned.
///
/// Three states rather than two because the caller turns this into a
/// permanent decision, and "the server said no" and "the server did not
/// answer" must not become the same decision.
#[derive(Debug)]
pub enum ProbeOutcome {
    /// The server answered and speaks the vector-search family.
    Supported,
    /// The server answered and does not — or this connection is
    /// configured in a way the parser cannot read. Permanent.
    Unsupported(CacheError),
    /// The probe never reached an answer. Says nothing about the server,
    /// so a caller that records verdicts should ask again.
    Inconclusive(CacheError),
}

impl RedisSemanticCache {
    /// Connect on a policy of this store's own.
    ///
    /// Only for a standalone vector store. In the gateway this is the
    /// second connection of the cache subsystem and must share the exact
    /// cache's policy — use [`RedisSemanticCache::connect_with`].
    pub async fn connect(cfg: &RedisConnConfig) -> Result<Self, CacheError> {
        Self::connect_with(cfg, &aibp_redis::FailurePolicy::new(cfg)).await
    }

    /// Connect sharing `policy` with the exact cache.
    ///
    /// Same `cache.redis` config the exact cache uses, and still its OWN
    /// connection so the two do not serialize on one pipeline — only the
    /// failure policy is shared, so a request that already paid the
    /// command budget on the exact half short-circuits here instead of
    /// paying it again.
    pub async fn connect_with(
        cfg: &RedisConnConfig,
        policy: &aibp_redis::FailurePolicy,
    ) -> Result<Self, CacheError> {
        // `connect_bounded`, not `connect_with`: the gateway awaits this
        // before it binds a listener, and the driver's own retry schedule
        // for the initial connect runs for minutes against an unreachable
        // Redis — see `aibp_redis::connect_bounded`.
        let conn = aibp_redis::connect_bounded(cfg, policy)
            .await
            .map_err(|e| CacheError::Backend(format!("redis connect: {e}")))?;
        Ok(Self::from_conn(conn))
    }

    /// Build the store around a connection the caller already has — the
    /// bootstrap's, which it opened to ask whether this server does
    /// vector search at all before publishing the store anywhere.
    pub fn from_conn(conn: RedisConn) -> Self {
        Self {
            conn,
            prefix: DEFAULT_PREFIX.into(),
            ensured: DashMap::new(),
            metrics: None,
        }
    }

    /// Count Redis operation failures on `metrics` (#1060).
    pub fn with_metrics(mut self, metrics: Metrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    fn note_failure(&self, op: &str) {
        if let Some(m) = &self.metrics {
            m.record_redis_failure(op);
        }
    }

    /// Namespace by environment id, mirroring the exact cache's
    /// isolation on a shared user-provided Redis.
    pub fn with_env_namespace(mut self, env_id: &str) -> Self {
        if !env_id.is_empty() {
            self.prefix = format!("{}:{}", self.prefix, env_id);
        }
        self
    }

    /// One-shot capability probe: succeeds iff the server speaks the
    /// vector-search command family AND the connection talks RESP2.
    /// A plain Redis 6/7 — or a `?protocol=resp3` connection, whose
    /// `FT.SEARCH` replies use a nested map shape this parser does not
    /// speak — degrades semantic matching visibly, never silently at
    /// request time.
