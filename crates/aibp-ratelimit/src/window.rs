//! Fixed-window counter.
//!
//! A single counter that resets at the start of every new window. Used
//! for both the per-minute and per-day dimensions; callers instantiate
//! one per dimension with the matching `window_secs`.
//!
//! Not thread-safe on its own — the caller is expected to hold the
//! `KeyState` guard before touching it. That keeps the hot path lock-
//! cheap: one `DashMap` shard + one `parking_lot::Mutex` per key.

/// Result of attempting to reserve capacity.
#[derive(Debug, PartialEq, Eq)]
pub enum WindowCheck {
    Ok,
    Full { retry_after_secs: u64 },
}

#[derive(Debug)]
pub struct FixedWindowCounter {
    window_secs: u64,
    window_start: u64,
    count: u64,
}

impl FixedWindowCounter {
    pub fn new(window_secs: u64) -> Self {
        assert!(window_secs > 0, "window_secs must be positive");
        Self {
            window_secs,
            window_start: 0,
            count: 0,
        }
    }

    pub fn window_secs(&self) -> u64 {
        self.window_secs
    }

    fn roll_if_stale(&mut self, now_secs: u64) {
        let bucket_start = (now_secs / self.window_secs) * self.window_secs;
        if bucket_start != self.window_start {
            self.window_start = bucket_start;
            self.count = 0;
        }
    }

    /// Check whether `delta` more units would fit under `limit`. If yes,
    /// commit them (increment counter) and return `Ok`. If no, return
    /// `Full` with seconds until the window rolls over.
    pub fn check_and_increment(&mut self, now_secs: u64, delta: u64, limit: u64) -> WindowCheck {
        self.roll_if_stale(now_secs);
        let would_be = self.count.saturating_add(delta);
        if would_be > limit {
            let remainder = self
                .window_secs
                .saturating_sub(now_secs.saturating_sub(self.window_start));
            return WindowCheck::Full {
                retry_after_secs: remainder.max(1),
            };
        }
        self.count = would_be;
        WindowCheck::Ok
    }

    /// Add to the counter without a check. Used on the post-deduct side
    /// for TPM/TPD — the token count isn't known until the upstream
    /// response has completed, so we record after the fact.
    pub fn add(&mut self, now_secs: u64, delta: u64) {
        self.roll_if_stale(now_secs);
        self.count = self.count.saturating_add(delta);
    }

