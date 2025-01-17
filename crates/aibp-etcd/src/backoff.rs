//! Exponential backoff used by the watch supervisor when reconnecting to
//! etcd (spec §2: 1s → 2 → 4 → 8 → 16 → 32 → 60s max).
//!
//! This is a pure data structure — it returns durations. The calling task is
//! responsible for actually sleeping.

use std::time::Duration;

pub const BASE_MS: u64 = 1_000;
pub const MAX_MS: u64 = 60_000;

#[derive(Debug, Clone)]
pub struct ExpBackoff {
    current_ms: u64,
    base_ms: u64,
    max_ms: u64,
}

impl Default for ExpBackoff {
    fn default() -> Self {
        Self::new(BASE_MS, MAX_MS)
    }
}

impl ExpBackoff {
    pub const fn new(base_ms: u64, max_ms: u64) -> Self {
        Self {
            current_ms: base_ms,
            base_ms,
            max_ms,
        }
    }

    /// Return the current delay and advance for the next call. Saturates at
    /// `max_ms` so long-running reconnect loops don't balloon past 60s.
    pub fn next_delay(&mut self) -> Duration {
        let d = Duration::from_millis(self.current_ms);
        self.current_ms = (self.current_ms.saturating_mul(2)).min(self.max_ms);
        d
    }

    /// Reset the backoff after a successful reconnect so the next failure
    /// restarts at `base_ms`.
    pub fn reset(&mut self) {
