//! Sender worker for the CP-side `/dp/telemetry` surface.
//!
//! Per prd-09a §9A.7B Phase 1:
//!
//! - Proxy handlers call [`UsageSink::try_emit`] (defined in aibp-obs)
//!   to push one event per chat completion onto an mpsc channel.
//! - This worker drains the channel, batches up to [`MAX_BATCH`]
//!   events or every [`FLUSH_INTERVAL`] (whichever fires first),
//!   POSTs the batch as `{ events: [...] }` to the CP's
//!   `/dp/telemetry` URL, and logs the outcome.
//! - On HTTP error the batch is re-sent — but only while the control
//!   plane's own answer proves re-sending cannot double-count. Every
//!   POST carries [`USAGE_BATCH_ID_HEADER`], the control plane records
//!   that id in the same transaction as the usage rows, and it answers
//!   every response from that handler with [`USAGE_BATCH_DEDUP_HEADER`].
//!   A failure whose response lacks that header — or carries it with an
//!   undefined value — is dropped, exactly as every failure was before.
//!   There is still no persistent disk queue: a batch is given up on once
//!   its OLDEST event is [`RETRY_BUDGET`] old (which can be before its
//!   first attempt, since the sender is single in-flight), or once the
//!   control plane has answered and refused it [`MAX_ANSWERED_FAILURES`]
//!   times in a row. The `received_at` column on the cp-api side records
//!   when CP saw the row, so dashboards distinguish "DP never sent" from
//!   "DP sent but CP rejected" via log correlation.
//!
//! mTLS: the sender presents the same on-disk bundle the heartbeat
//! worker uses. cp-api derives `env_id` and `dp_id` from the peer
//! cert SAN URI, so the request body doesn't carry them — same wire
//! shape as `/dp/heartbeat`.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::time::Instant;
use uuid::Uuid;

use aibp_obs::{Metrics, UsageEvent, UsageEventLabels, UsageSink};

use crate::heartbeat::MtlsBundle;

/// Maximum number of events accumulated per outbound POST. Pinned in
/// code rather than config — at >100 events/batch the request body
/// approaches gin's default `MaxMultipartMemory` plumbing on the
/// receiving side, and we'd rather flush more often than tune that.
const MAX_BATCH: usize = 100;

/// Cadence at which the worker flushes whatever it has buffered, even
/// if the buffer hasn't filled. Keeps fresh requests visible on
/// /usage and /logs within ~5s end-to-end.
const FLUSH_INTERVAL: Duration = Duration::from_secs(5);

/// In-memory bound on the proxy → worker channel. Beyond it `try_emit`
/// warns and the event is dropped (`sink_full`) — telemetry must not
/// back-pressure the request hot path.
///
/// Sized for the control plane being SLOW rather than for the steady
/// rate: one POST is in flight at a time — a batch being re-sent holds
/// that slot for as long as it keeps failing — so the queue is the only
/// thing holding the traffic that arrives meanwhile, and a batch this
/// worker gives up on is gone for good. A stability round measured 1.1–1.8s per batch
/// for 8s at 173 req/s — ~1.4k events behind a queue that held 1024, so
/// 793 were dropped. At 16384 the same stall is absorbed whole, and the
/// queue only overflows once a sustained arrival rate outruns delivery
/// for minutes rather than seconds.
///
/// Cost is bounded by occupancy, not by the bound: the channel allocates
/// in small blocks as events are pushed, so a queue that never fills
/// never holds the memory for one that did.
const QUEUE_CAPACITY: usize = 16_384;

/// Request header carrying the id this sender mints once per batch. Every
/// re-send of that batch repeats the value verbatim, which is what lets the
/// control plane recognise a batch it has already committed and answer it
/// without writing anything twice.
const USAGE_BATCH_ID_HEADER: &str = "X-Aibp-Usage-Batch-Id";

/// Response header the control plane sets on EVERY response its telemetry
/// handler produces — success and failure alike. It is the only evidence
/// this sender has that a re-send cannot double-count.
const USAGE_BATCH_DEDUP_HEADER: &str = "X-Aibp-Usage-Batch-Dedup";

/// The one value [`USAGE_BATCH_DEDUP_HEADER`] is defined to carry.
///
/// Matched exactly rather than by presence: the header is a capability
/// assertion, and the protocol pins its value, so anything else is a
/// control plane this sender does not understand — including a future one
/// that uses the value to say something narrower. Reading such a header as
/// "de-duplication is on" is the one mistake that bills twice.
const USAGE_BATCH_DEDUP_ENABLED: &str = "1";

/// First wait before a batch is re-sent; doubles per attempt up to
/// [`RETRY_MAX_BACKOFF`].
const RETRY_INITIAL_BACKOFF: Duration = Duration::from_secs(1);

/// Ceiling on the wait between re-sends.
const RETRY_MAX_BACKOFF: Duration = Duration::from_secs(30);

/// How long a batch may be re-sent, measured from its OLDEST event's
/// `occurred_at` — NOT from its first attempt.
///
/// Bounded by billing, not by patience: cp-api's `usagepush` seals each
/// UTC hour's billing counters at `hour start + settleDelay + 1h`
/// (`settleDelay` is 1 hour today), and an event whose `occurred_at` falls
/// at the end of an hour is already near `hour start + 1h` when it is
/// emitted. A budget equal to `settleDelay` would therefore leave zero
/// margin: the rows land, and the hour they belong to has already been
/// billed without them. 30 minutes of event age keeps 30 minutes of margin.
///
/// Measuring from the first ATTEMPT would only hold that margin for the
/// batch at the head of the queue: this sender is single in-flight, so a
/// batch waiting behind one that burned the whole budget is already half an
/// hour old before its own first attempt, and its own budget would carry it
/// past the seal. A batch that is already past the budget when it reaches
/// the head is therefore dropped WITHOUT an attempt. Change either side
/// only together with the other's comment — the control-plane half is in
/// `internal/cpapi/usagepush` and prd-09 §9.6.6.
const RETRY_BUDGET: Duration = Duration::from_secs(30 * 60);

/// Consecutive failures that CARRIED A RESPONSE before a batch is given up
/// on, whatever the budget has left.
///
/// The control plane classifies a permanently unacceptable batch as a
/// non-retryable 4xx, which this sender already drops at once. This is the
/// safety net for the case that classification misses: a control plane
/// answering `5xx` for a batch it can never accept would otherwise hold the
/// single in-flight channel for the whole budget, and the queue behind it —
/// every event the gateway records meanwhile — overflows long before that,
/// which is a far larger loss than the batch itself.
///
/// A failure with NO response does not count against this cap: that is the
/// control-plane outage this feature exists for, and it is bounded by the
/// budget instead.
const MAX_ANSWERED_FAILURES: usize = 8;

/// `aibp_usage_event_drops_total{reason}` for a batch given up on without
/// ever being re-sent: the control plane answered without
/// [`USAGE_BATCH_DEDUP_HEADER`] (so re-sending could double-count), the
/// failure was not retryable, or the gateway is shutting down.
const DROP_SEND_FAILED: &str = "send_failed";

/// `aibp_usage_event_drops_total{reason}` for a batch that ran out of room
/// to keep trying: its events aged past [`RETRY_BUDGET`] (with or without
/// an attempt ever being made), or it was answered and refused
/// [`MAX_ANSWERED_FAILURES`] times in a row. Distinct from
/// [`DROP_SEND_FAILED`], which says the very first failure could not be
/// re-sent at all.
const DROP_RETRY_BUDGET_EXHAUSTED: &str = "retry_budget_exhausted";

/// Path the telemetry worker POSTs to, under `managed.cp_base_url`.
/// Derived from the heartbeat URL by swapping the suffix, so the two
/// stay in lock-step on a `cp_base_url` change.
pub const TELEMETRY_PATH: &str = "/dp/telemetry";

/// Configuration for the sender. Mirrors `HeartbeatConfig` — the URL
/// is the absolute `/dp/telemetry` endpoint on cp-api, the bundle is
/// the externally provisioned on-disk mTLS material, and `interval`
/// is the flush cadence (kept overridable so tests can speed up).
#[derive(Debug, Clone)]
pub struct TelemetryConfig {
    pub url: String,
    pub interval: Duration,
    pub mtls: MtlsBundle,
}

impl TelemetryConfig {
    /// Build with default flush interval (5s).
    pub fn new(url: String, mtls: MtlsBundle) -> Self {
        Self {
            url,
            interval: FLUSH_INTERVAL,
            mtls,
        }
    }
}

/// Spawn the worker. Returns:
///   - a [`UsageSink`] the proxy uses to enqueue events;
///   - a [`tokio::task::JoinHandle`] the caller awaits at shutdown
///     so the final in-flight batch drains cleanly.
///
/// The worker stops when `cancel` flips to `true` AND the channel is
/// drained (one final flush so we don't lose the tail). Errors during
/// individual flushes are logged, not propagated — same contract as
/// heartbeat::spawn.
pub fn spawn(
    cfg: TelemetryConfig,
    metrics: Metrics,
    mut cancel: watch::Receiver<bool>,
) -> (UsageSink, tokio::task::JoinHandle<()>) {
    let (tx, rx) = tokio::sync::mpsc::channel(QUEUE_CAPACITY);
    // Attached here as well as at the wiring point: this function holds the
    // handle, so a caller cannot end up with a sink whose queue drops are
    // invisible while the worker's are counted. (The wiring point still
    // attaches it, because the no-control-plane branch builds a
    // `UsageSink::disabled()` that never comes through here and still has
    // `sink_disabled` to report.)
    let sink = UsageSink::new(tx).with_metrics(metrics.clone());
    let handle = tokio::spawn(async move {
        run(cfg, metrics, rx, &mut cancel).await;
    });
    (sink, handle)
}

/// Run `serving` to completion, then flip `stop`, the signal the worker
/// was [`spawn`]ed with, so it drains what is queued and exits.
///
/// The worker must not stop on the drain's `cancel`: a connection accepted
/// before the drain ended is still served after it, and that request's
/// UsageEvent is owed like any other. Stopping only once the proxy has
/// stopped serving is what keeps those events from landing in a queue
/// nobody reads. A Realtime session counts as serving until it has
/// emitted its own event.
pub async fn stop_after<T>(
    serving: impl std::future::Future<Output = T>,
    stop: &watch::Sender<bool>,
) -> T {
    let served = serving.await;
    let _ = stop.send(true);
    served
}

async fn run(
    cfg: TelemetryConfig,
    metrics: Metrics,
    mut rx: tokio::sync::mpsc::Receiver<UsageEvent>,
    cancel: &mut watch::Receiver<bool>,
) {
    let client = match build_client(&cfg.mtls) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            tracing::error!(error = %e, "telemetry: build mTLS client failed; worker disabled");
            // Nothing will ever be delivered: strict budget mode must see it.
            metrics.usage_delivery().note_waiting();
            return;
        }
    };
    let mut ticker = tokio::time::interval(cfg.interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    let mut buffer: Vec<UsageEvent> = Vec::with_capacity(MAX_BATCH);
    let mut state = SenderState::default();

    tracing::info!(
        url = %cfg.url,
        flush_interval_secs = cfg.interval.as_secs(),
        max_batch = MAX_BATCH,
        retry_budget_secs = RETRY_BUDGET.as_secs(),
        "telemetry sender started (mTLS)",
    );

    loop {
        tokio::select! {
            // New event from the proxy. Buffer it; flush if we hit
            // the batch ceiling so a steady high-throughput stream
            // doesn't starve cp-api on a 5s cadence.
            maybe_event = rx.recv() => {
                match maybe_event {
                    Some(event) => {
                        metrics.usage_delivery().note_waiting();
                        buffer.push(event);
                        if buffer.len() >= MAX_BATCH {
                            flush(&client, &cfg, &metrics, &mut state, &mut buffer, Retry::Allowed, cancel).await;
                        }
                    }
                    None => {
                        // All senders dropped — proxy is shutting down.
                        // Drain anything left and exit.
                        flush(&client, &cfg, &metrics, &mut state, &mut buffer, Retry::Disabled, cancel).await;
                        tracing::info!("telemetry sender: channel closed, exiting");
                        return;
                    }
                }
            }
            _ = ticker.tick() => {
                if !buffer.is_empty() {
                    fill_ready_batch(&mut buffer, &mut rx);
                    flush(&client, &cfg, &metrics, &mut state, &mut buffer, Retry::Allowed, cancel).await;
                }
            }
            _ = cancel.changed() => {}
        }
        // A POST that reached the control plane cleared the waiting mark;
        // whatever is still queued behind it waits from now.
        if !buffer.is_empty() || !rx.is_empty() {
            metrics.usage_delivery().note_waiting();
        }
        // Checked here rather than inside the `cancel` branch because a
        // flush above may have consumed the change notification while it
        // was waiting to re-send — `changed()` reports each version once,
        // so a branch that only fires on the notification would never see
        // the shutdown and the drain would never run.
        if *cancel.borrow() {
            // Final drain — post whatever is still queued, in
            // batches of at most MAX_BATCH. This is the one path
            // that can meet a FULL queue (every other flush
            // happens at or below the ceiling), and one POST of
            // everything queued is exactly what the ceiling
            // exists to prevent: cp-api rejects an oversized body
            // and the whole backlog is gone, unretried.
            //
            // `Retry::Disabled`: every batch here gets one attempt. Waiting
            // out a backoff would hold the whole shutdown open for a
            // control plane that is already failing.
            loop {
                fill_ready_batch(&mut buffer, &mut rx);
                if buffer.is_empty() {
                    break;
                }
                flush(
                    &client,
                    &cfg,
                    &metrics,
                    &mut state,
                    &mut buffer,
                    Retry::Disabled,
                    cancel,
                )
                .await;
            }
            tracing::info!("telemetry sender shutting down");
            return;
        }
    }
}

/// Whether a failed batch may be re-sent, or must be given up on after one
/// attempt. Shutdown takes [`Retry::Disabled`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Retry {
    Allowed,
    Disabled,
}

/// The one piece of state that outlives a single batch: what the most
/// recent exchange with the control plane said about batch de-duplication.
#[derive(Debug, Default)]
struct SenderState {
    /// Whether the most recent response this sender received carried
    /// [`USAGE_BATCH_DEDUP_HEADER`]. Starts `false` — until a response
    /// proves otherwise, this sender behaves exactly as it did before
    /// re-sending existed.
    dedup_seen: bool,
}

impl SenderState {
    /// Decide whether the batch that just produced `failure` may be re-sent,
    /// and record what the exchange said about the control plane.
    ///
    /// **Judged per response, never cached across exchanges.** dp-manager
    /// runs several replicas, a rolling upgrade puts old and new pods behind
    /// one Service, and a control-plane rollback to a version without batch
    /// de-duplication is supported. A "we saw the header once" flag would
    /// therefore keep re-sending to a pod that counts every re-send again.
    /// So: a response that carries the header and a retryable status may be
    /// re-sent; a response without the header may not, and clears the flag.
    ///
    /// A failure with NO response — connect error, timeout — carries no
    /// evidence at all, and that is the failure a control-plane outage
    /// actually produces. It falls back to the flag: re-send only if the
    /// most recent response this sender received carried the header and
    /// nothing since has come back without it.
    fn may_resend(&mut self, failure: &SendFailure) -> bool {
        match failure {
            SendFailure::Response {
                dedup, retryable, ..
            } => {
                self.dedup_seen = *dedup;
                *dedup && *retryable
            }
            SendFailure::NoResponse { .. } => self.dedup_seen,
        }
    }
}

fn fill_ready_batch(
    buffer: &mut Vec<UsageEvent>,
    rx: &mut tokio::sync::mpsc::Receiver<UsageEvent>,
) {
    while buffer.len() < MAX_BATCH {
        match rx.try_recv() {
            Ok(event) => buffer.push(event),
            Err(_) => break,
        }
    }
}

/// POST one batch and clear the buffer, re-sending it while that is safe.
/// Errors are logged, not propagated — telemetry losses must not stall the
/// worker.
async fn flush(
    client: &reqwest::Client,
    cfg: &TelemetryConfig,
    metrics: &Metrics,
    state: &mut SenderState,
    buffer: &mut Vec<UsageEvent>,
    retry: Retry,
    cancel: &mut watch::Receiver<bool>,
) {
    if buffer.is_empty() {
        return;
    }
    // Move events out into the request body; clear the buffer
    // unconditionally so a hung CP doesn't grow the buffer
    // indefinitely (worst case we drop the batch on error).
    let events: Vec<UsageEvent> = std::mem::take(buffer);
    buffer.reserve(MAX_BATCH);

    deliver(client, cfg, metrics, state, &events, retry, cancel).await;
}

/// Deliver one batch, re-sending the SAME batch — same id, same events, same
/// order — until it lands, until re-sending stops being safe, or until
/// [`RETRY_BUDGET`] runs out. Nothing else is sent meanwhile: the worker is
/// single in-flight by design, and arriving events queue up behind it.
async fn deliver(
    client: &reqwest::Client,
    cfg: &TelemetryConfig,
    metrics: &Metrics,
    state: &mut SenderState,
    events: &[UsageEvent],
    retry: Retry,
    cancel: &mut watch::Receiver<bool>,
) {
    let batch_id = Uuid::new_v4();
    let count = events.len();
    let budget = remaining_budget(events);
    if budget.is_zero() {
        // Already past the billing window the budget protects — see
        // `RETRY_BUDGET`. Sending it would land rows in an hour that has been
        // billed without them, so it is given up on unattempted.
        drop_batch(
            metrics,
            DROP_RETRY_BUDGET_EXHAUSTED,
            events,
            batch_id,
            0,
            None,
        );
        return;
    }
    let deadline = Instant::now() + budget;
    let mut backoff = RETRY_INITIAL_BACKOFF;
    let mut attempts = 0usize;
    let mut answered_failures = 0usize;
    let mut resending = false;
    // Flipped when shutdown interrupts a backoff: the batch in hand gets one
    // final attempt, and then this worker stops holding the drain open.
    let mut last_attempt = retry == Retry::Disabled;

    loop {
        attempts += 1;
        let failure = match send(client, cfg, batch_id, events).await {
            Attempt::Delivered { dedup, rejected } => {
                metrics.usage_delivery().note_reached();
                state.dedup_seen = dedup;
                // Delivered and final: the control plane judged these events
                // and would refuse them again, so there is nothing to re-send.
                // What there is, is a hole in the usage record that nothing
                // else reports.
                if rejected > 0 {
                    metrics.record_usage_events_rejected(rejected);
                    tracing::warn!(
                        %batch_id,
                        count,
                        rejected,
                        "control plane rejected usage events in an accepted telemetry batch (events dropped)",
                    );
                }
                if resending {
                    tracing::warn!(
                        %batch_id,
                        count,
                        attempts,
                        "telemetry batch delivered after re-sending",
                    );
                } else {
                    tracing::debug!(count, "telemetry batch flushed");
                }
                return;
            }
            Attempt::Failed(failure) => failure,
        };

        if let SendFailure::Response { status, .. } = &failure {
            answered_failures += 1;
            // A content rejection is the control plane judging the batch:
            // delivery works, these events just will not be counted.
            if *status == reqwest::StatusCode::UNPROCESSABLE_ENTITY {
                metrics.usage_delivery().note_reached();
            }
        }
        let may_resend = state.may_resend(&failure);
        if !may_resend || last_attempt {
            drop_batch(
                metrics,
                DROP_SEND_FAILED,
                events,
                batch_id,
                attempts,
                Some(&failure),
            );
            return;
        }

        let now = Instant::now();
        if answered_failures >= MAX_ANSWERED_FAILURES || now >= deadline {
            drop_batch(
                metrics,
                DROP_RETRY_BUDGET_EXHAUSTED,
                events,
                batch_id,
                attempts,
                Some(&failure),
            );
            return;
        }
        if !resending {
            resending = true;
            tracing::warn!(
                %batch_id,
                count,
                error = %failure,
                budget_secs = RETRY_BUDGET.as_secs(),
                "telemetry batch failed; re-sending (the control plane de-duplicates by batch id)",
            );
        }

        // Never sleep past the budget: the last attempt happens at the
        // deadline, not one backoff after it.
        let wait = backoff.min(deadline - now);
        tokio::select! {
            _ = tokio::time::sleep(wait) => {}
            // `Err` means the watch itself is gone, which only happens as
            // the process tears down. Treated as shutdown, because a
            // channel that resolves instantly forever would otherwise turn
            // the backoff into a hot loop of POSTs.
            changed = cancel.changed() => {
                if changed.is_err() {
                    last_attempt = true;
                }
            }
        }
        if *cancel.borrow() {
            last_attempt = true;
        }
        backoff = (backoff * 2).min(RETRY_MAX_BACKOFF);
    }
}

/// What is left of [`RETRY_BUDGET`] for this batch, measured from its OLDEST
/// event rather than from now: the sender is single in-flight, so a batch
/// that waited behind a long re-send is already old when it first goes out,
/// and the budget exists to keep its rows inside the control plane's billing
/// window rather than to cap how long this worker tries. `Duration::ZERO`
/// means the batch is already past it.
///
/// An event whose `occurred_at` does not parse cannot be aged, so it does not
/// shorten anything — what to do with a malformed timestamp is the control
/// plane's call, by its own rules.
fn remaining_budget(events: &[UsageEvent]) -> Duration {
    let now = chrono::Utc::now();
    let Some(oldest) = events
        .iter()
        .filter_map(|event| chrono::DateTime::parse_from_rfc3339(&event.occurred_at).ok())
        .map(|at| at.with_timezone(&chrono::Utc))
        .min()
    else {
        return RETRY_BUDGET;
    };
    // `to_std` fails on a negative span — an event stamped in the future,
    // which ages nothing.
    let age = (now - oldest).to_std().unwrap_or_default();
    RETRY_BUDGET.saturating_sub(age)
}

/// Give up on a batch: count every event it carried against the existing
/// drop counter under `reason`, and log the one line that closes the retry
/// the `re-sending` line opened.
///
/// Attribution is thinner here than at the queue: `UsageSink::try_emit`
/// takes the model and ProviderKey dimensions from the emitting handler's
/// label set, and the queue carries events, not label sets. The member pair
/// comes off the event exactly as it does there — same fields, same
/// `unknown` fallback — so "whose usage records were lost" stays answerable
/// for the one dimension the event itself supplies.
fn drop_batch(
    metrics: &Metrics,
    reason: &'static str,
    events: &[UsageEvent],
    batch_id: Uuid,
    attempts: usize,
    failure: Option<&SendFailure>,
) {
    for event in events {
        metrics.record_usage_event_drop(
            reason,
            UsageEventLabels {
                user_id: non_empty(&event.user_id),
                user_name: non_empty(&event.user_name),
                ..UsageEventLabels::default()
            },
        );
    }
    let error = match failure {
        Some(failure) => failure.to_string(),
        // `attempts = 0` beside it: there is no failure to name, because
        // nothing was sent.
        None => "older than the retry budget; not attempted".to_string(),
    };
    tracing::warn!(
        %batch_id,
        count = events.len(),
        attempts,
        reason,
        error,
        // Wording held verbatim from before re-sending existed: the
        // control-plane e2e log scans allowlist this line by its exact text
        // (`e2e/cases/dp_harness_test.go`, `dashboard/tests/e2e/dp-harness.ts`),
        // and an offline window is expected to produce it. The two lines that
        // bracket a re-send are new text and need allowlisting there.
        "telemetry batch failed (events dropped)",
    );
}

fn non_empty(value: &str) -> &str {
    if value.is_empty() {
        "unknown"
    } else {
        value
    }
}

#[derive(Debug, Serialize)]
struct TelemetryBody<'a> {
    events: &'a [UsageEvent],
}

/// The control plane's `2xx` answer to a batch. Decoded loosely — a newer
/// control plane may add fields or drop this one.
#[derive(Debug, Deserialize)]
struct TelemetryAnswer {
    #[serde(default)]
    rejected: u64,
}

/// What one POST of a batch came back as.
#[derive(Debug)]
enum Attempt {
    /// The control plane accepted the batch — including the case where it
    /// recognised a batch id it had already committed and wrote nothing.
    /// `dedup` reports whether the response carried
    /// [`USAGE_BATCH_DEDUP_HEADER`].
    Delivered {
        dedup: bool,
        /// Events the control plane refused inside the accepted batch —
        /// the `rejected` count of its `{accepted, rejected}` answer.
        rejected: u64,
    },
    Failed(SendFailure),
}

#[derive(Debug)]
enum SendFailure {
    /// The control plane answered. `dedup` says whether that response
    /// carried [`USAGE_BATCH_DEDUP_HEADER`]; `retryable` says whether the
    /// status is one a re-send could clear.
    Response {
        status: reqwest::StatusCode,
        dedup: bool,
        retryable: bool,
        error: anyhow::Error,
    },
    /// No response at all — connect failure, timeout, TLS error. This
    /// exchange says nothing about what the control plane supports.
    NoResponse { error: anyhow::Error },
}

impl std::fmt::Display for SendFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SendFailure::Response { error, .. } | SendFailure::NoResponse { error } => {
                write!(f, "{error:#}")
            }
        }
    }
}

/// A status a re-send can clear: the control plane was there but could not
/// take the batch right now. Everything else — a `400` for a malformed
/// batch id or body, and every other 4xx — is the control plane refusing
/// this batch, which no amount of re-sending changes.
fn is_retryable(status: reqwest::StatusCode) -> bool {
    status.is_server_error()
        || status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
}

async fn send(
    client: &reqwest::Client,
    cfg: &TelemetryConfig,
    batch_id: Uuid,
    events: &[UsageEvent],
) -> Attempt {
    let resp = client
        .post(&cfg.url)
        // Same as /dp/heartbeat — no Authorization header; cp-api
        // derives identity from the peer cert SAN URI.
        .header(USAGE_BATCH_ID_HEADER, batch_id.to_string())
        .json(&TelemetryBody { events })
        .send()
        .await
        .with_context(|| format!("POST {}", cfg.url));
    let resp = match resp {
        Ok(resp) => resp,
        Err(error) => return Attempt::Failed(SendFailure::NoResponse { error }),
    };

    // Read off THIS response, never remembered: see `SenderState::may_resend`.
    let dedup = resp
        .headers()
        .get(USAGE_BATCH_DEDUP_HEADER)
        .is_some_and(|value| value.as_bytes() == USAGE_BATCH_DEDUP_ENABLED.as_bytes());
    let status = resp.status();
    if status.is_success() {
        // A body that is not the expected answer reads as nothing rejected:
        // the batch was accepted, and there is no count to report.
        let rejected = resp
            .text()
            .await
            .ok()
            .and_then(|body| serde_json::from_str::<TelemetryAnswer>(&body).ok())
            .map_or(0, |answer| answer.rejected);
        return Attempt::Delivered { dedup, rejected };
    }
    let body = resp.text().await.unwrap_or_default();
    Attempt::Failed(SendFailure::Response {
        status,
        dedup,
        retryable: is_retryable(status),
        error: anyhow!(
            "telemetry {} returned {} — {}",
            cfg.url,
            status,
            body.trim().chars().take(200).collect::<String>()
        ),
    })
}

/// Build the mTLS reqwest client. Identical shape to heartbeat's
/// build_client — extracted out of heartbeat.rs would be nicer but
/// pulling that into a shared module is post-MVP polish and would
/// expand this PR's scope. The two clients are independently
