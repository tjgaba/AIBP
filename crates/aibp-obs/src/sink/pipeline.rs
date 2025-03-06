//! The shared, per-sink delivery pipeline.
//!
//! Generalises the proven `aibp-server` telemetry worker (bounded mpsc →
//! batch → flush) into a reusable component every sink runs behind, and adds
//! what telemetry deliberately skipped: retry with exponential backoff and
//! drop-with-metric backpressure. One pipeline per sink, so a slow or down
//! sink can never stall another or the request hot path.
//!
//! Division of labour: the pipeline owns *flow control* — a bounded queue,
//! count/time batching, retry/backoff and drop accounting. The sink owns
//! *wire encoding*, including chunking a batch down to its own per-request
//! byte limit inside `append_batch` (only the sink knows the encoded size).

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use tokio::sync::{mpsc, watch};
// The retry budget is measured on the same clock the backoff sleeps on, so
// a paused-clock test drives the whole ladder rather than only its sleeps.
use tokio::time::Instant;

use super::{
    ErrorRedactor, EventBatch, IdempotencyMarker, ObservabilitySink, SinkError, SinkRecord,
};
use crate::metrics::Metrics;

/// Tuning for a [`SinkPipeline`]. Defaults mirror the telemetry worker
/// (100-record batches, 5s flush) plus a time-budgeted retry.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Bound on the producer→worker queue. When full, `try_enqueue` drops
    /// the record (counted) rather than blocking the request hot path.
    pub queue_capacity: usize,
    /// Flush once this many records have buffered.
    pub max_batch: usize,
    /// Flush whatever is buffered at least this often.
    pub flush_interval: Duration,
    /// How long a [`SinkError::is_transient`] batch keeps being retried,
    /// measured from its FIRST attempt. When the budget is spent the batch
    /// is dropped (counted as `retries_exhausted`). `0` = no retry.
    ///
    /// A budget rather than an attempt count because what a receiver
    /// outage has is a duration, not a number of tries: at 200ms doubling
    /// to 5s, four attempts gave up 3.0s in, so a one-minute 503 window
    /// lost every batch that started inside it — measured, 19 batches and
    /// 824 records. Attempts are the wrong unit to express "survive an
    /// outage of length X" in, and tuning the count to reach X makes the
    /// early retries pointlessly dense.
    pub retry_budget: Duration,
    /// First retry delay; doubles each attempt up to `max_backoff`.
    pub base_backoff: Duration,
    /// Ceiling on the backoff delay, and on a `Retry-After` the sink asks
    /// for.
    pub max_backoff: Duration,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            // Deep enough to hold what arrives while one batch is being
            // retried: the retry budget is minutes now, and this queue is
            // what stands between that and losing the newest records.
            // It is also what a stalled exporter now holds in memory,
            // which is not free on the one path where records are not
            // shared between exporters: a full-capture exporter owns its
            // records, prompt and completion included.
            queue_capacity: 8192,
            max_batch: 100,
            flush_interval: Duration::from_secs(5),
            retry_budget: Duration::from_secs(300),
            base_backoff: Duration::from_millis(200),
            max_backoff: Duration::from_secs(30),
        }
    }
}

/// Live delivery counters for one sink, shared between the producer handle
/// and the worker. Cheap atomics; read via [`SinkStats::snapshot`].
///
/// Lifetime note: the stats live as long as the pipeline. A reconfigured
/// or removed-then-re-added exporter gets a fresh pipeline (see
/// `ExporterPipelines::get_or_create`) and therefore fresh zeroed
/// counters — consumers (heartbeat `exporter_health`, #519 D.2) must
/// treat the counters as resettable, not lifetime-of-process totals.
#[derive(Debug, Default)]
pub struct SinkStats {
    sent: AtomicU64,
    dropped: AtomicU64,
    retries: AtomicU64,
    delivered_batches: AtomicU64,
    failed_batches: AtomicU64,
    /// Unix seconds of the most recent batch outcome; 0 = never.
    last_success_unix: AtomicI64,
    last_failure_unix: AtomicI64,
    last_error: Mutex<Option<String>>,
}

/// A point-in-time read of [`SinkStats`] for health / dashboard surfaces.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SinkStatsSnapshot {
    /// Records the sink confirmed it accepted.
    pub sent: u64,
    /// Records dropped — queue-full backpressure plus retry-exhausted /
    /// permanent failures.
    pub dropped: u64,
    /// Retry attempts made across all batches.
    pub retries: u64,
    /// Batches the sink acknowledged.
    pub delivered_batches: u64,
    /// Batches given up on after retries (or a permanent error).
    pub failed_batches: u64,
    /// Masked excerpt of the most recent failed delivery attempt — one
    /// that will be retried as well as one that dropped its batch.
    /// Cleared on the next successful delivery, so `Some` means
    /// "currently failing".
    pub last_error: Option<String>,
    /// Unix seconds of the most recent successful batch delivery.
    pub last_success_unix: Option<i64>,
    /// Unix seconds of the most recent dropped batch. Unlike
    /// `last_error` this persists across later successes — it answers
    /// "when did this exporter last lose data".
    pub last_failure_unix: Option<i64>,
}

fn now_unix_secs() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

impl SinkStats {
    fn add_sent(&self, n: u64) {
        self.sent.fetch_add(n, Ordering::Relaxed);
    }
    fn add_dropped(&self, n: u64) {
        self.dropped.fetch_add(n, Ordering::Relaxed);
    }
    fn add_retries(&self, n: u64) {
        self.retries.fetch_add(n, Ordering::Relaxed);
    }
    fn record_batch_delivered(&self) {
        self.delivered_batches.fetch_add(1, Ordering::Relaxed);
        self.last_success_unix
            .store(now_unix_secs(), Ordering::Relaxed);
    }
    fn record_batch_failed(&self) {
        self.failed_batches.fetch_add(1, Ordering::Relaxed);
        self.last_failure_unix
            .store(now_unix_secs(), Ordering::Relaxed);
    }
    fn set_error(&self, detail: String) {
        *self.last_error.lock() = Some(detail);
    }
    fn clear_error(&self) {
        *self.last_error.lock() = None;
    }

    /// Read the current counters.
    pub fn snapshot(&self) -> SinkStatsSnapshot {
        let to_opt = |v: i64| (v != 0).then_some(v);
        SinkStatsSnapshot {
            sent: self.sent.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            retries: self.retries.load(Ordering::Relaxed),
            delivered_batches: self.delivered_batches.load(Ordering::Relaxed),
            failed_batches: self.failed_batches.load(Ordering::Relaxed),
            last_error: self.last_error.lock().clone(),
            last_success_unix: to_opt(self.last_success_unix.load(Ordering::Relaxed)),
            last_failure_unix: to_opt(self.last_failure_unix.load(Ordering::Relaxed)),
        }
    }
}

/// Cheap, clonable producer handle the request hot path uses to enqueue
/// records. Cloning shares the same queue and stats.
#[derive(Clone)]
pub struct SinkHandle {
    name: Arc<str>,
    tx: mpsc::Sender<Arc<SinkRecord>>,
    stats: Arc<SinkStats>,
    /// Prometheus view of the drop counters below. `SinkStats` is the
    /// heartbeat's view and resets whenever an exporter is reconfigured
    /// (see its lifetime note), so it cannot answer "has this exporter
    /// ever lost data" across a config change; the counter family can.
    metrics: Option<Metrics>,
}

impl SinkHandle {
    /// Records waiting in the queue, not counting a batch the worker has
    /// already taken off it.
    pub fn queued(&self) -> u64 {
        (self.tx.max_capacity() - self.tx.capacity()) as u64
    }

    /// Non-blocking enqueue. Returns `false` (and counts a drop) when the
    /// bounded queue is full or the worker has stopped — never blocks the
    /// request hot path.
    pub fn try_enqueue(&self, record: Arc<SinkRecord>) -> bool {
        match self.tx.try_send(record) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.stats.add_dropped(1);
                self.record_drop("queue_full");
                tracing::debug!(sink = %self.name, "sink queue full; record dropped");
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.stats.add_dropped(1);
                self.record_drop("worker_stopped");
                false
            }
        }
    }

    fn record_drop(&self, reason: &str) {
        if let Some(m) = &self.metrics {
            m.record_otlp_fanout_drop(&self.name, reason, 1);
        }
    }

    /// Snapshot of this sink's delivery counters.
    pub fn stats(&self) -> SinkStatsSnapshot {
        self.stats.snapshot()
    }

    /// Stable sink name (logs / metrics labels).
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// The per-sink worker: drains the queue, batches, and delivers with
/// retry/backoff. Build with [`SinkPipeline::new`]; the caller spawns
/// [`SinkPipeline::run`].
pub struct SinkPipeline {
    sink: Arc<dyn ObservabilitySink>,
    cfg: PipelineConfig,
    rx: mpsc::Receiver<Arc<SinkRecord>>,
    stats: Arc<SinkStats>,
    metrics: Option<Metrics>,
    redactor: ErrorRedactor,
}

impl SinkPipeline {
    /// Build a pipeline for one sink. Returns the producer handle and the
    /// worker; spawn `worker.run(cancel)` on the runtime.
    pub fn new(
        sink: Arc<dyn ObservabilitySink>,
        cfg: PipelineConfig,
    ) -> (SinkHandle, SinkPipeline) {
        Self::with_metrics(sink, cfg, None)
    }

    /// As [`Self::new`], with the Prometheus handle the fan-out counters
    /// are emitted on. `None` keeps the pipeline usable from tests and
    /// from any caller that has no recorder.
    pub fn with_metrics(
        sink: Arc<dyn ObservabilitySink>,
