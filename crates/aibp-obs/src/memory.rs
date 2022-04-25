//! Memory readings taken at scrape time: the allocator's own counters, the
//! process as the kernel sees it, the memory limit it runs under, the
//! async runtimes' task counts, and how much each in-process store holds.
//!
//! Everything here is read when Prometheus asks, never on the request
//! path. Each reading is O(1) or bounded by something small and fixed
//! (a file under `/proc`, a runtime count, a shard count) — a probe that
//! would have to walk a store is not added at all. The one exception is
//! `process_open_fds`, which counts `/proc/self/fd` entries exactly as the
//! standard process collector does, and so grows with open connections.

use std::sync::{Arc, Mutex};

/// One in-process store's current size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ComponentReading {
    /// `None` for a store measured only in bytes.
    pub entries: Option<u64>,
    /// Exact bytes held, only where the store already accounts them.
    pub bytes: Option<u64>,
}

type ComponentProbe = Box<dyn Fn() -> ComponentReading + Send + Sync>;
type ExporterQueuesProbe = Box<dyn Fn() -> Vec<(String, u64)> + Send + Sync>;

/// What the scrape reads beyond the recorder: component stores,
/// registered by whoever owns them. Cheap to clone; every clone
/// sees the same registrations.
#[derive(Clone, Default)]
pub struct MemoryProbes {
    inner: Arc<Mutex<ProbeSet>>,
}

#[derive(Default)]
struct ProbeSet {
    components: Vec<(&'static str, ComponentProbe)>,
    exporter_queues: Option<ExporterQueuesProbe>,
}

impl std::fmt::Debug for MemoryProbes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryProbes").finish_non_exhaustive()
    }
}

impl MemoryProbes {
    pub fn new() -> Self {
        Self::default()
    }

    /// Report a store under `component = name`. `read` runs on every
    /// scrape, off the async runtime, and must be O(1).
    pub fn register_component(
        &self,
        name: &'static str,
        read: impl Fn() -> ComponentReading + Send + Sync + 'static,
    ) {
        self.inner
            .lock()
            .expect("memory probes")
            .components
            .push((name, Box::new(read)));
    }

    /// Report each exporter's queue depth under `component =
    /// exporter_queue`, labelled by exporter name.
    pub fn register_exporter_queues(
        &self,
        read: impl Fn() -> Vec<(String, u64)> + Send + Sync + 'static,
    ) {
        self.inner.lock().expect("memory probes").exporter_queues = Some(Box::new(read));
    }

    pub(crate) fn read_exporter_queues(&self) -> Vec<(String, u64)> {
        let set = self.inner.lock().expect("memory probes");
        set.exporter_queues
            .as_ref()
            .map_or_else(Vec::new, |read| read())
    }

    /// Readings summed per component name: a store that exists once per
    /// worker registers once per worker and reports as one.
    pub(crate) fn read_components(&self) -> Vec<(&'static str, ComponentReading)> {
        let set = self.inner.lock().expect("memory probes");
        let mut out: Vec<(&'static str, ComponentReading)> = Vec::new();
        for (name, read) in &set.components {
            let reading = read();
            match out.iter_mut().find(|(n, _)| n == name) {
                Some((_, sum)) => {
                    sum.entries = add(sum.entries, reading.entries);
                    sum.bytes = add(sum.bytes, reading.bytes);
                }
                None => out.push((name, reading)),
            }
        }
        out
    }
}

fn add(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a + b),
        (a, b) => a.or(b),
    }
}

/// Every async runtime in the process, by name. Process-wide rather than
/// per [`MemoryProbes`] because a thread-per-core worker builds its runtime
/// deep inside the listener, far from any handle to the metrics.
static RUNTIMES: Mutex<Vec<(String, tokio::runtime::Handle)>> = Mutex::new(Vec::new());

/// Report `handle`'s task counts under `runtime = name`.
pub fn register_runtime(name: impl Into<String>, handle: tokio::runtime::Handle) {
    RUNTIMES
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push((name.into(), handle));
}

pub(crate) fn for_each_runtime(mut visit: impl FnMut(&str, &tokio::runtime::Handle)) {
    let runtimes = RUNTIMES.lock().unwrap_or_else(|p| p.into_inner());
    for (name, handle) in runtimes.iter() {
        visit(name, handle);
    }
}

/// The allocator's own byte counts, after advancing its statistics epoch
/// so they are current. `None` where jemalloc is not the allocator.
