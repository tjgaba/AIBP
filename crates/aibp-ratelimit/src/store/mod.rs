//! Pluggable counter backend behind the [`crate::Limiter`].
//!
//! The limiter itself only knows about *buckets* (an opaque key) and a
//! [`RateLimit`]; where the counters actually live is a [`RateStore`].
//!
//! - [`local::LocalStore`] keeps the historical per-process in-memory
//!   counters (a `DashMap` of fixed-window counters). This is the default
//!   and is behaviour-identical to the pre-#798 limiter.
//! - [`redis::RedisStore`] keeps the counters in a shared Redis so every
//!   DP replica in a cluster enforces ONE global window — the fix for
//!   api7/AIBP-Cloud#798, where N replicas multiplied every limit by N.
//!
//! Two phases mirror the limiter's contract:
//! - **acquire** (request path, async): concurrency gate + token
//!   check-only + request check-and-increment, all-or-nothing per bucket.
//! - **commit** (request path success, async): post-deduct token add +
//!   concurrency release.
//! - **release** / **add_tokens** (after-the-fact, sync): concurrency
//!   release on drop, and the streaming post-stream token add. These are
//!   sync because they run from `Drop` and from the synchronous SSE
//!   completion callback; the Redis impl makes them fire-and-forget.

use std::time::Duration;

use aibp_core::RateLimit;
use async_trait::async_trait;

use crate::error::RateLimitError;
use crate::limiter::RateLimitStatus;

pub mod local;
pub mod redis;

pub(crate) const SECOND_SECS: u64 = 1;
pub(crate) const MINUTE_SECS: u64 = 60;
pub(crate) const HOUR_SECS: u64 = 60 * 60;
pub(crate) const DAY_SECS: u64 = 24 * 60 * 60;

/// Dimension names. Both stores name the same window identically —
/// they are the Redis key segment AND the `x-ratelimit-scope` value a
/// 429 reports, so a client cannot be told `rpm` by one backend and
/// `RPM` by the other.
pub(crate) const DIM_RPS: &str = "rps";
pub(crate) const DIM_RPM: &str = "rpm";
pub(crate) const DIM_RPH: &str = "rph";
pub(crate) const DIM_RPD: &str = "rpd";
pub(crate) const DIM_TPM: &str = "tpm";
pub(crate) const DIM_TPD: &str = "tpd";

/// Result of trying to renew a distributed streaming concurrency lease.
///
/// Only [`StreamLeaseRefresh::Missing`] is definitive: the member was no
/// longer present in the shared semaphore. The passthrough SSE relay uses
/// that signal to end an already-headed response rather than continue outside
/// its configured concurrency limit. `Unavailable` includes backends that
/// cannot report an outcome and Redis transport failures; those retain the
/// rate limiter's established fail-open behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamLeaseRefresh {
    Renewed,
    Missing,
    Unavailable,
}

/// A windowed request/token dimension active on a [`RateLimit`]:
/// `(name, window_secs, limit)`. Shared by both stores so the Redis key
/// layout and the local counter set never drift.
pub(crate) struct Dim {
    pub name: &'static str,
    pub window_secs: u64,
    pub limit: u64,
