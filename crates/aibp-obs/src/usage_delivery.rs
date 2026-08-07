//! Whether usage events are reaching the control plane.
//!
//! The control plane's budget counters are fed only by the usage events this
//! gateway delivers, so a budget it reports as not exhausted is only as
//! current as the last delivery. The telemetry sender records here when
//! events start waiting and when a POST reaches the control plane; strict
//! budget enforcement and `aibp_usage_delivery_unhealthy_seconds` read it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Delivery is unhealthy since T when usage events have been waiting since T
/// and no POST has reached the control plane since.
#[derive(Debug, Default)]
pub struct UsageDeliveryHealth {
    /// Milliseconds of T on a monotonic clock (see [`mono_ms`]); `0` while
    /// nothing is waiting. Monotonic so a wall-clock step cannot move the
    /// strict-mode decision.
    waiting_since_ms: AtomicU64,
}

/// Milliseconds since a process-wide origin placed a day in the past, so an
/// explicit T up to a day back still has a positive reading.
fn mono_ms(at: Instant) -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(|| {
        let now = Instant::now();
        now.checked_sub(Duration::from_secs(86_400)).unwrap_or(now)
    });
