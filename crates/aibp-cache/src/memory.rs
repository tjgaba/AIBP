//! In-memory backend backed by `moka`.
//!
//! TTL strategy:
//! - The constructor's `ttl` argument is the **fallback** TTL — used
//!   when the proxy calls `put` (no per-policy override available).
//! - When the proxy calls `put_with_ttl` it ships the matching
//!   `CachePolicy::ttl_seconds`. Each entry then expires according to
//!   its own policy. moka's `Expiry` trait reads the per-entry TTL
//!   we stash next to the response.

use aibp_gateway::ChatResponse;
use async_trait::async_trait;
use moka::future::Cache as MokaCache;
use moka::Expiry;
use std::time::{Duration, Instant};

use crate::cache::{Cache, CacheError};

pub const DEFAULT_TTL: Duration = Duration::from_secs(300);
pub const DEFAULT_CAPACITY: u64 = 10_000;

/// What we actually store inside moka — the response plus the TTL the
/// caller asked for. The Expiry impl below reads the second field on
/// `expire_after_create` to set the per-entry deadline.
#[derive(Debug, Clone)]
struct Entry {
    response: ChatResponse,
    ttl: Duration,
}

#[derive(Debug)]
pub struct MemoryCache {
    inner: MokaCache<String, Entry>,
    /// Fallback TTL used by the no-override `put` path. Kept for the
    /// `ttl()` accessor + tests; not consulted by the Expiry impl.
    ttl: Duration,
}

/// Per-entry expiry that defers to the value's stashed `ttl`.
/// `expire_after_read` / `expire_after_update` return `None` so reads
/// don't extend an entry's life (semantic is "expires N seconds from
/// insert", not "expires N seconds from last access").
struct PerEntryExpiry;

impl Expiry<String, Entry> for PerEntryExpiry {
    fn expire_after_create(
        &self,
        _key: &String,
        value: &Entry,
        _current_time: Instant,
    ) -> Option<Duration> {
        Some(value.ttl)
    }
}

impl MemoryCache {
    pub fn new(ttl: Duration, capacity: u64) -> Self {
        let inner = MokaCache::builder()
            .max_capacity(capacity)
            .expire_after(PerEntryExpiry)
            .build();
        Self { inner, ttl }
    }

    pub fn with_defaults() -> Self {
        Self::new(DEFAULT_TTL, DEFAULT_CAPACITY)
