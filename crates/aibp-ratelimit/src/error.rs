//! Limiter error taxonomy.
//!
//! Uses [`aibp_core::RateLimitScope`] so the proxy layer can plug the
//! error straight into its OpenAI-style envelope without translation.

use aibp_core::RateLimitScope;

/// Retry hint reported for a concurrency rejection.
///
/// A concurrency slot frees when some in-flight request finishes, which
/// the gateway cannot predict — unlike a windowed dimension there is no
/// reset instant to report. One minute is the hint the established
/// ecosystem's proxy limiters emit for the same rejection, so clients
/// tuned against those back off identically here. It is an interop
/// choice, not a measurement: do not "tune" it without redoing that
/// comparison.
pub const CONCURRENCY_RETRY_AFTER_SECS: u64 = 60;

/// Dimension name reported for a concurrency rejection. The windowed
/// dimensions report the `Dim::name` the store already keys them by
/// (`rps` / `rpm` / `rph` / `rpd` / `tpm` / `tpd`).
pub const CONCURRENCY_DIMENSION: &str = "concurrency";

/// The single limit that produced a rejection, and its state at that
/// moment. Carries what the caller-facing `x-ratelimit-*` headers on a
/// 429 report, so the response layer never has to re-derive which of a
/// key's limits actually fired.
///
/// `dimension` is finer-grained than [`RateLimitScope`]: the scope only
/// separates request-counting from token-counting (it labels the
/// rejection metric), while this names the exact window — `rpm` and
/// `rpd` share a scope but are different limits with different reset
/// instants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimitDetail {
    /// `rps` | `rpm` | `rph` | `rpd` | `tpm` | `tpd` | `concurrency`.
    pub dimension: &'static str,
    /// The configured cap for that dimension. Requests for `rp*`,
    /// tokens for `tp*`, in-flight slots for `concurrency` — the unit
    /// follows the dimension, which is why the wire reports both.
    pub limit: u64,
