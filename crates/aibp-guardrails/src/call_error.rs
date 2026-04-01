//! What a failed remote guardrail call knows beyond its failure class.
//!
//! Every remote kind buckets a failure into a small enum (`IoError`,
//! `Timeout`, `MalformedResponse`, …) because those buckets are what the
//! bypass tags and metric labels are made of. The bucket alone does not tell
//! an operator *why*: `IoError` is a DNS failure, a refused connection, a TLS
//! error and a connection the peer reset, all at once. [`CallFailure`] carries
//! the rest, and each kind's "<provider> call failed" warn logs it as the same
//! fields — `http_status`, `error`, `error_kind`, `elapsed_ms` — so the family
//! cannot drift.
//!
//! [`CallClock`] also owns the call's deadline: `timeout_ms` bounds each HTTP
//! call end to end, so every await on its response — the send, an error
//! body, the JSON decode — goes through [`CallClock::within`]. A check that
//! makes several calls (chunks, Presidio's analyze then anonymize) gives each
//! its own `timeout_ms`, as before.

// Only the feature-gated HTTP kinds use the clock; `error_chain` and
// `error_kind` are used unconditionally.
#![cfg_attr(
    not(any(
        feature = "azure-content-safety",
        feature = "aliyun-text-moderation",
        feature = "lakera",
        feature = "openai-moderation",
        feature = "presidio",
    )),
    allow(dead_code)
)]

use std::time::Duration;

use tokio::time::Instant;

/// A failure bucket plus the cause the warn logs next to it.
#[derive(Debug)]
pub(crate) struct CallFailure<F> {
    pub(crate) failure: F,
    /// The response status, when a response arrived before the failure.
    pub(crate) http_status: Option<u16>,
    /// The underlying error with its whole `source()` chain, or only where it
    /// failed for a response that did not decode; `None` when the failure is
    /// a bucketed status or a timer, which carry no error value.
    pub(crate) error: Option<String>,
    /// For a reqwest error, which phase it failed in (see [`error_kind`]).
    pub(crate) error_kind: Option<&'static str>,
    /// Time from just before the request was sent to the failure.
    pub(crate) elapsed_ms: u64,
}

impl<F> CallFailure<F> {
    /// A failure with no cause attached, for tests that drive a kind's
    /// failure handling directly.
    #[cfg(test)]
    pub(crate) fn bare(failure: F) -> Self {
        Self {
            failure,
            http_status: None,
            error: None,
            error_kind: None,
            elapsed_ms: 0,
        }
    }
}

/// Started right before a guardrail call is sent; every failure of that call
/// is built from it so the elapsed time is measured the same way everywhere,
/// and every await of that call is bounded by its one deadline.
pub(crate) struct CallClock {
    started: Instant,
    deadline: Instant,
    http_status: Option<u16>,
}

impl CallClock {
    /// Start the clock for a call bounded by `timeout` end to end.
    pub(crate) fn start(timeout: Duration) -> Self {
        let started = Instant::now();
        Self {
            started,
            deadline: started + timeout,
            http_status: None,
        }
    }

    /// Run `fut` against the call's deadline. `Err` means the deadline
    /// passed, which every kind reports as its `Timeout` failure — whether
