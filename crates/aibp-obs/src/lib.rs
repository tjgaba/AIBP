//! aibp-obs — observability primitives shared by the proxy and admin
//! crates.
//!
//! Scope for PR #14:
//! - [`init_tracing`] installs the process-wide tracing subscriber.
//! - [`access_log::AccessLog`] — one-line structured request log, called
//!   by the proxy handler at end-of-request.
//! - [`metrics::Metrics`] — Prometheus counters + histogram for
//!   requests/duration/rate-limits/tokens.
//! - [`sink`] — pluggable observability-sink framework: the
//!   capability-typed [`sink::ObservabilitySink`] adapter contract
//!   (AIBP-Cloud#692).

#![deny(rust_2018_idioms)]

pub mod access_log;
pub mod genai;
pub mod heap_profile;
mod log_writer;
pub mod memory;
pub mod metric_labels;
pub mod metrics;
pub mod otlp_http_sink;
pub mod output;
mod prometheus;
mod scrape;
pub mod sink;
pub mod trace;
pub mod usage;
pub mod usage_delivery;

use std::io::IsTerminal as _;
use std::sync::OnceLock;
use std::time::Duration;

use aibp_core::ObservabilityConfig;
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

pub use access_log::{
    AccessLog, AccessLogRecord, CacheAccessLog, McpAccessLog, SemanticAccessLog, SemanticFallback,
};
pub use genai::{
    genai_provider_name, GenAiRequestParams, HttpServerFacts, SpanFacts, UpstreamFacts,
};
pub use metrics::{
    client_type_from_user_agent, A2aCallOutcome, A2aLabels, BudgetGauges, BudgetLabels,
    CancelledLabels, ClientTypeClassifier, DeploymentLabels, DeploymentState, GaugeFamily,
    GaugeLiveness, HistogramBuckets, LatencyLabels, LatencySide, LiveGaugeSeries, LlmUsage,
    Metrics, RequestLabels, RequestOutcome, UsageEventLabels, UsageLabels,
};
pub use otlp_http_sink::{content_capture_cap, OtlpHttpFanOut, OtlpSink};
pub use output::{
    responses_finish_reason, OutputCapture, OutputCollector, OutputWire, ResponsesFinishObserver,
};
pub use sink::{
    AliyunSlsSink, BatchUnit, CapturedContent, ChannelKey, DatadogSink, EventBatch,
    ExporterPipelines, IdempotencyMarker, IdempotencyScheme, ObservabilitySink, OrderingScope,
    PipelineConfig, SinkAck, SinkCapabilities, SinkContent, SinkError, SinkHandle, SinkHealth,
    SinkPipeline, SinkRecord, SinkResult, SinkStatsSnapshot, SCHEMA_VERSION,
};
pub use trace::{
    parse_traceparent, screen_tracestate, RemoteTraceContext, RequestTraceBundle, SpanEmit,
    SpanRole, TraceEmission, TRACEPARENT_HEADER, TRACESTATE_HEADER,
};
pub use usage::{
    GatewayEmbeddingCall, GatewayEmbeddingOutcome, GatewayEmbeddingPurpose,
    GatewayEmbeddingUsageSource, UsageEvent, UsageSink,
};
pub use usage_delivery::UsageDeliveryHealth;

#[derive(Debug, thiserror::Error)]
pub enum ObsError {
    #[error("invalid log filter directive {directive:?}: {source}")]
    Filter {
        directive: String,
        #[source]
        source: tracing_subscriber::filter::ParseError,
    },
    #[error("tracing subscriber already initialised")]
    AlreadyInitialised,
}

/// Third-party log targets pinned below WARN. Applied after the
/// configured level and after `RUST_LOG`, so they hold for these targets
/// either way — a `log`-crate record's level is fixed at its callsite and
/// a subscriber can only filter it, never re-level it, so keeping these
/// out of the log is the available form of "not a warning".
///
/// `lofty` is the audio-metadata reader behind the transcription duration
/// probe (`aibp-proxy::audio`). Every real mp3 upload logs one or more
/// parse observations at WARN — `Chunk exceeds reader size, stopping`,
/// `MPEG: Using bitrate to estimate duration` — that describe the
