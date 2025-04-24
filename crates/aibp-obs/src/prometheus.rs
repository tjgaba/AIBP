//! Per-series storage keeps scrape work off the recording path. Labels are
//! escaped once on the first scrape; histogram samples use a concurrent queue
//! and the exporter's existing distribution/quantile implementation.

use std::{
    collections::HashMap,
    fmt::Write,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use crossbeam_queue::SegQueue;
use metrics::{
    atomics::AtomicU64, Counter, CounterFn, Gauge, GaugeFn, Histogram, HistogramFn, Key, KeyName,
    Metadata, Recorder as MetricsRecorder, SharedString, Unit,
};
use metrics_exporter_prometheus::{
    formatting::{sanitize_label_key, sanitize_metric_name, write_help_line, write_type_line},
    Distribution, DistributionBuilder,
};
use metrics_util::registry::Registry;
use quanta::Instant;

struct Labels {
    name: String,
    key: Key,
    text: OnceLock<String>,
}

impl Labels {
    fn new(key: &Key) -> Self {
        Self {
            name: sanitize_metric_name(key.name()),
            key: key.clone(),
            text: OnceLock::new(),
        }
    }

    fn write(
        &self,
        output: &mut String,
        suffix: Option<&str>,
        extra: Option<(&str, &str)>,
        value: impl std::fmt::Display,
    ) {
        output.push_str(&self.name);
        if let Some(suffix) = suffix {
            output.push('_');
            output.push_str(suffix);
        }
        let labels = self.text.get_or_init(|| {
            let mut text = String::new();
            for (index, label) in self.key.labels().enumerate() {
                if index != 0 {
                    text.push(',');
                }
                write!(text, "{}=\"", sanitize_label_key(label.key()))
                    .expect("writing to a String");
                // Values are raw, never pre-escaped. Treating a pair of
                // backslashes as an existing escape aliases distinct series.
                for ch in label.value().chars() {
                    match ch {
                        '\\' => text.push_str("\\\\"),
                        '"' => text.push_str("\\\""),
                        '\n' => text.push_str("\\n"),
                        ch => text.push(ch),
                    }
                }
                text.push('"');
            }
            text
        });
        if !labels.is_empty() || extra.is_some() {
            output.push('{');
            output.push_str(labels);
            if let Some((name, value)) = extra {
                if !labels.is_empty() {
                    output.push(',');
                }
                output.push_str(name);
                output.push_str("=\"");
                output.push_str(value);
                output.push('"');
            }
            output.push('}');
        }
        writeln!(output, " {value}").expect("writing to a String");
    }
}

struct Scalar {
    labels: Labels,
    value: AtomicU64,
}

impl Scalar {
    fn new(key: &Key) -> Self {
        Self {
            labels: Labels::new(key),
            value: AtomicU64::new(0),
        }
    }
}

impl CounterFn for Scalar {
    fn increment(&self, value: u64) {
        CounterFn::increment(&self.value, value);
    }
    fn absolute(&self, value: u64) {
        self.value.absolute(value);
    }
}

impl GaugeFn for Scalar {
    fn increment(&self, value: f64) {
        GaugeFn::increment(&self.value, value);
    }
    fn decrement(&self, value: f64) {
        self.value.decrement(value);
    }
    fn set(&self, value: f64) {
        self.value.set(value);
    }
}

struct DistributionSeries {
    labels: Labels,
    kind: &'static str,
    pending: SegQueue<(f64, Instant)>,
    distribution: Mutex<Distribution>,
}

impl HistogramFn for DistributionSeries {
    fn record(&self, value: f64) {
        self.pending.push((value, Instant::now()));
    }
}

impl DistributionSeries {
    fn drain(&self, distribution: &mut Distribution) {
        // Bound this drain to the current backlog so ongoing writers cannot
        // keep a scrape busy indefinitely. New samples stay queued for next time.
        let count = self.pending.len();
        let mut samples = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let Some(sample) = self.pending.pop() else {
                break;
            };
            samples.push(sample);
            if samples.len() == 64 {
                distribution.record_samples(&samples);
                samples.clear();
            }
        }
        if !samples.is_empty() {
            distribution.record_samples(&samples);
        }
    }

    fn upkeep(&self) {
        if self.pending.is_empty() {
            return;
        }
        let mut distribution = self.distribution.lock().expect("metric distribution");
        self.drain(&mut distribution);
    }

    fn render(&self, output: &mut String) {
        let mut distribution = self.distribution.lock().expect("metric distribution");
        self.drain(&mut distribution);
        let (sum, count) = match &*distribution {
            Distribution::Summary(summary, quantiles, sum) => {
                let snapshot = summary.snapshot(Instant::now());
                for quantile in quantiles.iter() {
                    self.labels.write(
                        output,
                        None,
                        Some(("quantile", &quantile.value().to_string())),
                        snapshot.quantile(quantile.value()).unwrap_or(0.0),
                    );
                }
                (*sum, summary.count() as u64)
            }
            Distribution::Histogram(histogram) => {
                for (bound, count) in histogram.buckets() {
                    self.labels.write(
                        output,
                        Some("bucket"),
                        Some(("le", &bound.to_string())),
                        count,
                    );
                }
                self.labels.write(
                    output,
                    Some("bucket"),
                    Some(("le", "+Inf")),
                    histogram.count(),
                );
                (histogram.sum(), histogram.count())
            }
        };
        self.labels.write(output, Some("sum"), None, sum);
        self.labels.write(output, Some("count"), None, count);
    }
}

/// Exposition text accumulated until it is worth handing to the response.
///
/// A warmed scrape at this deployment's cardinality is hundreds of
/// megabytes, and a body built in one piece is that much memory faulted
/// in, zeroed and given back to the kernel on every scrape. Handing it
/// over in pieces makes a scrape's peak cost this buffer rather than the
/// exposition's size, and the concatenation of the pieces is the same
/// text either way — the boundaries fall between whole series.
struct Chunks<'a> {
    buffer: String,
    emit: &'a mut dyn FnMut(String) -> bool,
    /// Cleared once the response is gone and there is nothing to render
    /// for any more.
    wanted: bool,
}

/// Target size of one handed-over piece. Large enough that the handover
/// is noise next to formatting the series in it, small enough that a
/// scrape's peak is a constant rather than a function of cardinality.
const CHUNK_BYTES: usize = 256 * 1024;

impl Chunks<'_> {
    fn new(emit: &mut dyn FnMut(String) -> bool) -> Chunks<'_> {
        Chunks {
            buffer: String::with_capacity(CHUNK_BYTES),
            emit,
            wanted: true,
        }
    }

    /// Hand over what has accumulated if it has reached a full piece.
    /// Called between series, never inside one.
    fn hand_over_if_full(&mut self) {
        if self.buffer.len() >= CHUNK_BYTES {
            self.hand_over();
        }
    }
