//! Redis-backed exact-match response cache.
//!
//! Implements [`Cache`] against Redis through the shared
//! [`aibp_redis::RedisConn`], so the operator's `cache.redis.mode`
//! (`single` / `cluster` / `sentinel`) is honored transparently — `GET`
//! and `SET` route by their key on cluster, and sentinel failovers are
//! recovered via [`aibp_redis::RedisConn::note_error`].
//!
//! Storage shape: each entry is JSON-encoded `ChatResponse` stored under
//! key `<prefix>:<fingerprint>` with a TTL set on insert (`SET ... EX ttl`).
//! Reads are a single `GET`; misses return `Ok(None)`. Connection
//! failures map to `CacheError::Backend` and are logged — the proxy
//! treats them as cache misses and proceeds to the upstream.

use std::time::Duration;

use aibp_core::RedisConnConfig;
use aibp_gateway::ChatResponse;
use aibp_obs::metrics::Metrics;
use aibp_redis::ConnSlot;
use async_trait::async_trait;
use redis::AsyncCommands;

use crate::cache::{Cache, CacheError};

/// Default TTL — matches [`crate::DEFAULT_TTL`] so swapping memory ↔
/// redis backends doesn't change observable behaviour for the common case.
pub const DEFAULT_TTL: Duration = Duration::from_secs(300);
/// Default key namespace. Keeps cache keys from colliding with anything
/// else operators might run in the same Redis instance.
pub const DEFAULT_PREFIX: &str = "aibp:cache";

#[derive(Clone)]
pub struct RedisCache {
    conn: ConnSlot,
    ttl_secs: u64,
    prefix: String,
    /// Prometheus handle for `aibp_redis_failures_total`. A failed read
    /// degrades to a cache miss, which the outcome counter cannot tell
    /// apart from a cold cache — this is where a failing backend shows.
    metrics: Option<Metrics>,
}

impl std::fmt::Debug for RedisCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedisCache")
            .field("ttl_secs", &self.ttl_secs)
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

impl RedisCache {
    /// Connect on a policy of this cache's own.
    ///
    /// Only for a standalone exact cache. The gateway's cache subsystem
    /// also holds a vector-search connection to the same `cache.redis`,
    /// and the two must cool off together or one request pays the command
    /// budget on each — use [`RedisCache::connect_with`] there.
    pub async fn connect(cfg: &RedisConnConfig) -> Result<Self, CacheError> {
        Self::connect_with(cfg, &aibp_redis::FailurePolicy::new(cfg)).await
    }

    /// Connect sharing `policy` with the rest of the cache subsystem. The
    /// topology (`single` / `cluster` / `sentinel`) is selected by `mode`;
    /// see [`aibp_redis::connect_with`].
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
