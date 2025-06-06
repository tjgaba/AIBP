//! Pluggable observability-sink framework — the capability-typed adapter
//! contract that the shared delivery pipeline drives.
//!
//! One implementation per sink *family* (`http_batch`, `object_store`,
//! `warehouse_stream`, `otlp`); per-vendor behaviour (Aliyun SLS, Datadog,
//! …) is configuration plus pluggable encoder/signer traits, not a new
//! sink. The shared pipeline owns batching, retry/backoff, backpressure and
//! per-sink delivery state; a sink only encodes a batch and reports the
//! outcome.
//!
//! This module is the framework foundation (AIBP-Cloud#692, phase F1): the
//! trait + capability matrix + idempotency types. The shared pipeline (F2)
//! and the concrete sinks (SLS, …) build on it.

mod capabilities;
mod datadog;
mod manager;
mod object_store;
mod pipeline;
mod record;
mod redact;
mod sls;
mod truncate;

pub use capabilities::{
    BatchUnit, ChannelKey, IdempotencyMarker, IdempotencyScheme, OrderingScope, SinkCapabilities,
};
pub use datadog::{resolve_datadog_credential, DatadogSink};
pub use manager::ExporterPipelines;
pub use object_store::{build_object_store_sink, ObjectStoreSink};
pub use pipeline::{PipelineConfig, SinkHandle, SinkPipeline, SinkStatsSnapshot};
pub(crate) use record::is_mcp;
pub use record::{CapturedContent, EventBatch, SinkContent, SinkRecord, SCHEMA_VERSION};
pub use redact::ErrorRedactor;
pub use sls::{resolve_sls_credential, AliyunSlsSink};

use std::time::Duration;

use async_trait::async_trait;

/// Health snapshot a sink reports for the circuit-breaker and the dashboard.
#[derive(Debug, Clone)]
pub struct SinkHealth {
    pub healthy: bool,
    /// Masked, human-readable reason when unhealthy. Never contains secrets.
    pub detail: Option<String>,
}

impl SinkHealth {
    pub fn healthy() -> Self {
        Self {
            healthy: true,
            detail: None,
        }
    }

    pub fn unhealthy(detail: impl Into<String>) -> Self {
        Self {
            healthy: false,
            detail: Some(detail.into()),
        }
    }
}

/// Acknowledgement returned by a successful (possibly partial) delivery.
#[derive(Debug, Clone, Default)]
pub struct SinkAck {
    /// Number of records the sink accepted on this call.
    pub accepted: usize,
    /// For partial-success sinks, the index of the first record that failed
    /// — the pipeline retries from there. `None` = whole batch accepted.
    pub first_failed: Option<usize>,
    /// The idempotency marker now durably committed, if any (offset-token /
    /// file-sequence sinks). `None` for at-least-once sinks.
    pub committed: Option<IdempotencyMarker>,
}

/// Why a delivery failed. Drives the pipeline's retry/backoff/drop logic.
#[derive(Debug, thiserror::Error)]
pub enum SinkError {
    /// Transient — worth retrying with backoff (network, timeout, 5xx,
    /// throttle/429).
    #[error("transient sink error: {0}")]
    Transient(String),
    /// Transient, and the sink said how long to wait: a `Retry-After` on a
    /// 429 or a 503. Retrying sooner than asked is what turns a throttle
    /// into a longer one, so the pipeline waits the stated delay instead
    /// of its own backoff (bounded by `max_backoff` — a sink asking for
    /// an hour does not get to stall the queue behind it that long).
    #[error("transient sink error (retry after {retry_after:?}): {detail}")]
    Throttled {
        retry_after: Duration,
        detail: String,
    },
    /// Permanent for this batch — retrying it unchanged will fail again
    /// (auth/403, malformed payload, oversize). The pipeline stops hammering
    /// and surfaces a masked health error instead.
    #[error("permanent sink error: {0}")]
    Permanent(String),
}

impl SinkError {
    /// Whether the pipeline should retry this batch with backoff.
    pub fn is_transient(&self) -> bool {
        matches!(self, SinkError::Transient(_) | SinkError::Throttled { .. })
    }

    /// The delay the sink itself asked for, if it did.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            SinkError::Throttled { retry_after, .. } => Some(*retry_after),
            _ => None,
        }
    }
}

/// Whether a receiver's HTTP status is worth retrying: 5xx, 408 and 429.
/// Every other failure status is a config / auth / payload error that the
/// same batch meets again on retry. Shared by every HTTP-speaking sink so
/// the family cannot drift apart again.
pub(crate) fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    status.is_server_error()
        || status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
}

/// The [`SinkError`] for a non-success HTTP response: [`SinkError::Throttled`]
/// when a retryable status carried a `Retry-After`, [`SinkError::Transient`]
/// for any other retryable status, [`SinkError::Permanent`] otherwise.
pub(crate) fn http_status_error(
    status: reqwest::StatusCode,
    retry_after: Option<Duration>,
    detail: String,
) -> SinkError {
    if !is_retryable_status(status) {
        return SinkError::Permanent(detail);
    }
    match retry_after {
        Some(retry_after) => SinkError::Throttled {
            retry_after,
            detail,
        },
        None => SinkError::Transient(detail),
    }
}

/// The `Retry-After` on a throttled or overloaded response, as the HTTP
/// spec allows it: delta-seconds, or an HTTP date to wait until.
///
/// Read only for 429 and 503, the two statuses where it means "come back
/// later" rather than something about the resource. A value that is
/// absent, unparseable or already in the past yields `None`, leaving the
/// pipeline on its own backoff.
pub(crate) fn retry_after_of(
