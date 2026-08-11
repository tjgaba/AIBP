//! A bounded, lossy log sink: the request path never blocks on logging.
//!
//! The subscriber used to hand each formatted event straight to
//! `std::io::stderr`, from whatever thread produced it. In a container
//! that descriptor is a 64 KiB pipe to the runtime's log shim, and when
//! the shim stops draining it — kubelet rotating and gzipping the
//! container log is the routine cause, at this gateway's log volume every
//! ~40 seconds — the pipe fills and `write` blocks. With one request
//! worker per core that blocks the worker: measured on the benchmark
//! gateway, the only request thread sat in `pipe_write` for 0.65 s with
//! the process at 0.00 CPU, `/livez` took 663 ms, and every request in
//! flight finished in one burst when the pipe drained.
//!
//! So events go into a fixed-size queue and one dedicated thread drains
//! it. When the queue is full the NEW event is dropped — the alternative,
//! blocking the producer, is the bug. Drops are counted in
//! `aibp_log_lines_dropped_total` and, once the sink catches up, stated
//! once in a warning; a gap in the log that the log itself does not
//! account for would be worse than the gap.
//!
//! Two things deliberately stay synchronous. A panic still goes straight
//! to stderr, because the default panic hook writes there itself rather
//! than through the subscriber — nothing here may change that, though it
//! is worth knowing that a panic raised while the sink is stuck queues
//! behind the same descriptor lock the writer thread holds, exactly as it
//! did before any of this. And `shutdown` is called on the way out of
//! `main`, so a graceful exit empties the queue before the process goes.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crossbeam_queue::ArrayQueue;
use tracing_subscriber::fmt::MakeWriter;

/// Every event this process has ever dropped.
///
/// Read at scrape time rather than pushed: the writer thread starts in
/// `init_tracing`, long before `Metrics` exists, and this crate keeps no
/// global recorder for it to write to. `Metrics::sync_log_status` turns
/// it into `aibp_log_lines_dropped_total`.
static DROPPED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// How many log events have been dropped since the process started.
pub(crate) fn dropped_total() -> u64 {
    DROPPED_TOTAL.load(Ordering::Relaxed)
}

/// Queue depth, in events.
///
/// At the log volume that provokes this (a few hundred lines a second,
/// ~500 bytes each) it absorbs roughly a minute of a stalled sink for
/// about 16 MiB of resident memory — an order of magnitude more than the
/// stalls that were measured, and still bounded.
pub(crate) const CAPACITY: usize = 32_768;

/// How long the writer thread waits for work before looking again at the
/// drop counter and the shutdown flag.
const IDLE_POLL: Duration = Duration::from_millis(100);

struct Shared {
    queue: ArrayQueue<Vec<u8>>,
    /// Bytes of the lines in `queue`.
    queued_bytes: AtomicUsize,
    /// Events dropped and not yet named in a warning.
    unwarned: AtomicU64,
    /// Whether the writer is between taking work and finishing it. An
    /// empty queue is NOT an emptied one: the line the writer is parked
    /// inside `write` with has already been popped, so a drain that only
    /// looked at the queue would call a stuck sink drained and then join
    /// a thread that never returns.
    writing: AtomicBool,
    /// Set once, on the way out, to wake and retire the writer thread.
    stopping: AtomicBool,
    /// Guards nothing; paired with `wake` so the writer can sleep.
    idle: Mutex<()>,
    wake: Condvar,
}

impl Shared {
    fn push(&self, line: Vec<u8>) {
        // The writer retires as soon as it finds the queue empty with the
        // flag set, so an event enqueued after that point would sit there
        // with no consumer and no accounting. Counting it as dropped is
        // honest and cheap; SEALING the queue would mean the producer
        // taking a lock, which is the one thing this must never do. The
        // window left is between this load and the writer's exit, inside
        // a process that is already on its way out.
        if self.stopping.load(Ordering::Acquire) {
            DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let len = line.len();
        // Counted before the push so the writer, which subtracts on pop,
        // can never take the total below zero.
        self.queued_bytes.fetch_add(len, Ordering::Relaxed);
        if self.queue.push(line).is_err() {
            self.queued_bytes.fetch_sub(len, Ordering::Relaxed);
            // Counted here rather than by the writer thread, because the
            // writer is parked inside the stuck sink for exactly as long
            // as the drops are happening — folding them in from there
            // would publish zero for the whole window the metric exists
            // to describe.
            DROPPED_TOTAL.fetch_add(1, Ordering::Relaxed);
            self.unwarned.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // Cheap when nobody is parked, which is the case whenever the
        // sink is keeping up. A notification that lands in the window
        // between the writer's emptiness check and its park is lost, and
        // costs that line up to `IDLE_POLL`; closing it would need the
        // producer to take a lock, which is the thing this must not do.
        self.wake.notify_one();
    }

    /// Nothing queued and nothing in flight.
    fn drained(&self) -> bool {
        self.queue.is_empty() && !self.writing.load(Ordering::Acquire)
