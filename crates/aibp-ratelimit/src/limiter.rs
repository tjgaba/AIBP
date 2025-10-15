//! Two-phase limiter keyed on an opaque `key` (the caller's ApiKey id /
//! policy bucket in production), backed by a pluggable [`RateStore`].
//!
//! Phase 1 — **pre-commit**, called before the upstream request fires:
//! - check concurrency (acquire a slot or fail)
//! - check + increment RPS / RPM / RPH / RPD counters
//! - *check-only* TPM / TPD (we don't know the token cost yet)
//!
//! Phase 2 — **post-deduct**, called after the upstream response
//! completes:
//! - add actual `prompt_tokens + completion_tokens` to TPM / TPD
//! - release the concurrency slot
//!
//! The returned [`Reservation`] handle releases the concurrency slot on
//! drop if `commit_tokens` isn't called, so callers can't forget on the
//! error path.
//!
//! The counters live wherever the [`RateStore`] keeps them: the default
//! [`crate::store::local::LocalStore`] is per-process (historical
//! behaviour), while [`crate::store::redis::RedisStore`] shares them
//! across every DP replica so a cluster enforces one global window
//! (api7/AIBP-Cloud#798).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use aibp_core::RateLimit;

use crate::clock::Clock;
use crate::error::RateLimitError;
use crate::store::local::LocalStore;
use crate::store::{RateStore, StreamLeaseRefresh};

/// Current window state for a single key, returned by [`Limiter::peek`].
/// Used by the proxy handlers to inject the `x-ratelimit-*` response
/// headers that OpenAI SDK clients expect.
#[derive(Debug, Clone)]
pub struct RateLimitStatus {
    pub rpm_limit: Option<u64>,
    pub rpm_used: u64,
    pub rpm_reset_secs: u64,
    pub tpm_limit: Option<u64>,
    pub tpm_used: u64,
    pub tpm_reset_secs: u64,
    pub concurrency_limit: Option<u32>,
    pub in_flight: u32,
}

impl RateLimitStatus {
    pub fn rpm_remaining(&self) -> Option<u64> {
        self.rpm_limit.map(|lim| lim.saturating_sub(self.rpm_used))
    }
    pub fn tpm_remaining(&self) -> Option<u64> {
        self.tpm_limit.map(|lim| lim.saturating_sub(self.tpm_used))
    }
}

/// Two-phase limiter over a shared or local [`RateStore`].
pub struct Limiter {
    store: Arc<dyn RateStore>,
    /// Process-unique reservation id prefix (`<uuid>:`), so concurrency
    /// members are globally distinct across replicas in the shared store.
    member_prefix: String,
    seq: AtomicU64,
}

impl Limiter {
    /// Default per-process limiter (in-memory `LocalStore`).
    pub fn new() -> Self {
        Self::with_store(Arc::new(LocalStore::new()))
    }

    /// Build over a specific store — the server bootstrap passes a
    /// `RedisStore` when a shared backend is configured.
    pub fn with_store(store: Arc<dyn RateStore>) -> Self {
        Self {
            store,
            member_prefix: format!("{}:", uuid::Uuid::new_v4().simple()),
            seq: AtomicU64::new(0),
        }
    }

    /// Test helper: a local store driven by an injectable clock.
    pub fn local_with_clock<C: Clock>(clock: C) -> Self {
        Self::with_store(Arc::new(LocalStore::with_clock(clock)))
    }

    /// Rate-limit keys counted in this process (the in-memory backend);
    /// `0` when a shared store holds the counters.
    pub fn local_key_count(&self) -> u64 {
        self.store.local_key_count().unwrap_or(0)
    }

    fn next_member(&self) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        format!("{}{n}", self.member_prefix)
    }

    /// Pre-commit phase. Returns a [`Reservation`] that must be finalised
    /// via [`Reservation::commit_tokens`] or dropped to release the
    /// concurrency slot automatically.
    pub async fn pre_commit(
        &self,
        key: &str,
        limits: &RateLimit,
    ) -> Result<Reservation, RateLimitError> {
        let member = self.next_member();
        self.store.acquire(key, limits, &member).await?;
        let has_concurrency_slot = limits.concurrency.is_some();
        // Keep this state from acquire onward. A slow upstream-header phase
        // can discover a missing Redis member before the response is known
        // to be SSE; `into_stream_hold` forwards the stored value later.
        let (lease_loss, _) = tokio::sync::watch::channel(false);
        let refresh_task = spawn_lease_refresh(
            Arc::clone(&self.store),
            key.to_string(),
            member.clone(),
            has_concurrency_slot,
            Some(lease_loss.clone()),
        );
        Ok(Reservation {
            store: Arc::clone(&self.store),
            key: key.to_string(),
            member,
            has_concurrency_slot,
            refresh_task,
            lease_loss,
            committed: false,
        })
    }

    /// Add `tokens` to the post-deduct TPM/TPD counters for `key` without
    /// going through a [`Reservation`]. Used by the streaming chat path:
    /// at pre_commit time the upstream token cost isn't known, so the
    /// concurrency slot is held by a [`StreamConcurrencyGuard`] and the
    /// tokens are accounted here when the terminal SSE usage frame lands
    /// (issue #108). No-op on zero tokens.
    pub fn add_tokens_post_stream(&self, key: &str, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.store.add_tokens(key, tokens);
    }

    /// Snapshot of the current rate-limit state for a key, used to inject
    /// `x-ratelimit-*` response headers. Returns `None` when there is
    /// nothing meaningful to report. Read-only — affects no counters.
    pub async fn peek(&self, key: &str, limits: &RateLimit) -> Option<RateLimitStatus> {
        self.store.peek(key, limits).await
    }
}

/// Keep a distributed concurrency member alive from acquisition until the
/// request either commits, drops, or transfers the member to a stream hold.
///
/// A request can spend longer than the Redis concurrency TTL waiting for
/// upstream response headers. Starting at acquire, rather than only after
/// the SSE handoff, keeps that still-live request from being pruned first.
/// Local stores opt out, and callers outside a Tokio runtime retain the
/// backend's normal stale-lease recovery behavior.
fn spawn_lease_refresh(
    store: Arc<dyn RateStore>,
    key: String,
    member: String,
    has_concurrency_slot: bool,
    lease_loss: Option<tokio::sync::watch::Sender<bool>>,
) -> Option<tokio::task::JoinHandle<()>> {
    if !has_concurrency_slot {
        return None;
    }
    let interval = store.stream_lease_refresh_interval()?;
    tokio::runtime::Handle::try_current().ok().map(|handle| {
        handle.spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                if matches!(
                    store.refresh_stream_lease_outcome(&key, &member).await,
                    StreamLeaseRefresh::Missing
                ) {
                    if let Some(lease_loss) = &lease_loss {
                        // The response body may not have been polled yet, so
                        // no receiver may be subscribed at the exact moment
                        // Redis proves the member disappeared. Preserve this
                        // one-way state for the later body handoff instead of
                        // dropping a `watch::send` notification with zero
                        // receivers.
                        lease_loss.send_replace(true);
                    }
                    return;
                }
            }
        })
    })
}

/// Relay each reservation's durable lease-loss state into the one receiver a
/// streamed response selects on. A multi-layer reservation must stop when any
/// of its shared concurrency members disappears.
fn spawn_lease_loss_forwarder(
    mut source: tokio::sync::watch::Receiver<bool>,
    target: tokio::sync::watch::Sender<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    tokio::runtime::Handle::try_current().ok().map(|handle| {
        handle.spawn(async move {
            loop {
                if *source.borrow_and_update() {
                    target.send_replace(true);
                    return;
                }
                if source.changed().await.is_err() {
                    return;
                }
            }
        })
    })
}

impl Default for Limiter {
    fn default() -> Self {
        Self::new()
    }
}

/// Reservation guard. Dropping without a `commit_tokens` call is still
/// safe — the concurrency slot is released, just no tokens are counted.
pub struct Reservation {
    store: Arc<dyn RateStore>,
    key: String,
    member: String,
    has_concurrency_slot: bool,
    /// Starts at successful acquire, rather than at the later SSE handoff:
    /// a slow header phase is still an active request that owns this slot.
    refresh_task: Option<tokio::task::JoinHandle<()>>,
    /// Durable across the response-header / streaming-body handoff. A
    /// `watch::send` would drop a pre-body notification with no subscriber,
    /// while `send_replace` keeps the terminal state for the later hold.
    lease_loss: tokio::sync::watch::Sender<bool>,
    committed: bool,
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reservation")
            .field("key", &self.key)
            .field("committed", &self.committed)
            .finish()
    }
}

impl Reservation {
    fn stop_refresh(&mut self) {
        if let Some(task) = self.refresh_task.take() {
            task.abort();
        }
    }

    /// Post-deduct phase. Records the actual token cost against TPM/TPD
    /// and releases the concurrency slot.
    pub async fn commit_tokens(mut self, tokens: u64) {
        self.stop_refresh();
        self.store.commit(&self.key, tokens, &self.member).await;
        self.committed = true;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.stop_refresh();
        if self.committed {
            return;
        }
        self.store.release(&self.key, &self.member);
    }
}

