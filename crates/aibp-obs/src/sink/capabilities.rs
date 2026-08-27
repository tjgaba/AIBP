//! Capability descriptors for observability sinks.
//!
//! Each [`super::ObservabilitySink`] declares a [`SinkCapabilities`] so the
//! shared delivery pipeline (and control-plane validation) can adapt to the
//! sink's wire contract. At-least-once HTTP posts, stable-filename object
//! writes, and offset-token exactly-once streaming differ in how a batch is
//! sized, ordered, deduplicated and retried — the capability matrix makes
//! those differences data, not a fork in the pipeline.

use serde::{Deserialize, Serialize};

/// How a sink deduplicates re-delivered data after a producer restart.
///
/// The producer owns the marker; the sink interprets it. See
/// [`IdempotencyMarker`] for the matching runtime value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdempotencyScheme {
    /// Snowpipe-Streaming-style channel-scoped offset token: the sink
    /// commits a monotonic offset and resumes after the last committed one.
    SnowpipeOffsetToken,
    /// Object-store-style stable, monotonic file name: a retried upload
    /// reuses the same key so downstream (e.g. Snowpipe) dedups by filename.
    FileSequence {
        /// Template for the object key, e.g. `{dp_node}-{worker}-{seq}.ndjson`.
        filename_template: String,
    },
    /// No server-side dedup. Delivery is at-least-once; a stable per-record
    /// sequence field lets a downstream system dedup if it chooses to.
    None,
}

/// The runtime value matching an [`IdempotencyScheme`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdempotencyMarker {
    /// Monotonic offset for [`IdempotencyScheme::SnowpipeOffsetToken`].
    OffsetToken(u64),
    /// File sequence number for [`IdempotencyScheme::FileSequence`].
    FileSeq(u64),
    /// No marker — at-least-once delivery.
    None,
}

/// Ordering guarantee the sink relies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderingScope {
    /// Records must be delivered in order within a channel (warehouse stream).
    PerChannel,
    /// No cross-record ordering requirement (independent HTTP posts).
    None,
}

/// What unit the pipeline uses to bound a batch handed to this sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BatchUnit {
    /// Bound by record count.
    Records,
    /// Bound by encoded byte size.
    Bytes,
    /// Bound by whichever limit is hit first.
    Both,
}

/// Identifies one ordered delivery channel for a sink.
///
