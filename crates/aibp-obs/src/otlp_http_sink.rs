//! Per-env OTLP/HTTP exporter — emits one OTLP-shaped span per chat request
//! to each configured `ObservabilityExporter` (kind=otlp_http).
//!
//! ## Design
//!
//! cp-api projects every configured exporter onto kine at
//! `/aibp/<env>/observability_exporters/<uuid>`. The DP loads them via the
//! existing etcd watch into `AibpSnapshot::observability_exporters`. After
//! every chat completion the proxy hot path hands the resulting `UsageEvent`
//! plus the live snapshot's exporter list to [`OtlpHttpFanOut::fan_out`],
//! which:
//!
//! 1. Filters to enabled exporters with `kind = OtlpHttp`.
//! 2. Resolves each exporter's [`crate::sink::SinkPipeline`] (lazily started
//!    on first sighting, immediately consistent with the snapshot) and
//!    enqueues one OTLP span record into it. The pipeline batches, retries
//!    transient failures with backoff, and drops-with-metric under
//!    backpressure — all off the request hot path. Spans are encoded per
//!    OpenTelemetry's GenAI semantic conventions as released in
//!    semantic-conventions v1.41.1
//!    (<https://github.com/open-telemetry/semantic-conventions/blob/v1.41.1/docs/gen-ai/gen-ai-spans.md>),
//!    the SERVER span per the HTTP server span conventions of the same
//!    release.
//!
//! ## Per-exporter knobs (#519 B.2)
//!
//! - **`sample_rate`** — fraction of requests exported, decided per REQUEST
//!   from a deterministic FNV-1a hash of `request_id` (absent = 1.0). The
//!   decision happens at fan-out time, before any pipeline work, so a
//!   dropped request enqueues nothing for that exporter; and because every
//!   attempt span of one request shares the `request_id`, a trace is
//!   exported whole or not at all — consistently across retries/fallbacks.
//! - **`content_mode` / `content_max_bytes`** — same opt-in content capture
//!   the SLS / Datadog sinks use ([`content_record`]); under `full` a
//!   complete message exchange is carried as the conventions' structured
//!   `gen_ai.input.messages` / `gen_ai.output.messages` /
//!   `gen_ai.system_instructions` / `gen_ai.tool.definitions`, and anything
//!   else as `aibp.content.prompt` / `aibp.content.response` (plus
//!   `aibp.content_truncated` when cut). Defaults to `metadata_only`, where
//!   the record never carries content fields, so it cannot leak.
//!
//! ## What's intentionally NOT here yet
//!
//! - **No gRPC** — `otlp_grpc` is a separate kind we'll add when a user
//!   actually asks for it; the JSON-over-HTTP form works against every
//!   receiver in the wild and avoids pulling in tonic on the hot path.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{
    AibpSnapshot, AliyunSlsConfig, DatadogConfig, ExporterKind, ObjectStoreConfig,
    ObservabilityExporter, OtlpHttpConfig, SlsContentMode,
};
use aibp_core::snapshot::SnapshotHandle;
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::metrics::Metrics;
use crate::sink::is_mcp;
use crate::sink::{
    build_object_store_sink, resolve_datadog_credential, resolve_sls_credential, AliyunSlsSink,
    BatchUnit, CapturedContent, DatadogSink, ErrorRedactor, EventBatch, ExporterPipelines,
    IdempotencyMarker, IdempotencyScheme, ObservabilitySink, OrderingScope, PipelineConfig,
    SinkAck, SinkCapabilities, SinkContent, SinkError, SinkHealth, SinkRecord, SinkResult,
    SinkStatsSnapshot,
};
use crate::usage::{GatewayEmbeddingCall, UsageEvent};

/// Wall-clock duration of an OTLP/HTTP POST before we abandon it.
/// Tight on purpose — we never want a slow exporter to backlog tokio
/// tasks for a wedged user receiver.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// `service.name` until the gateway's configured
/// `observability.service_name` is handed over — the same default that key
/// has.
const DEFAULT_SERVICE_NAME: &str = "aibp";

/// The gateway's status for a caller that closed the request (nginx's 499).
const CLIENT_CLOSED_REQUEST: u16 = 499;

/// Fans usage events out to every configured observability exporter — any
/// [`ExporterKind`], dispatched per kind to the matching
/// [`crate::sink::ObservabilitySink`] — each via its own
/// [`crate::sink::SinkPipeline`] (batched, retried, backpressured). Cheap
/// clonable handle; the per-exporter pipelines and the shared `reqwest::Client`
/// live behind an `Arc`. Pipelines start lazily on first sighting of an
/// exporter (immediately consistent with the snapshot) and are stopped by
/// [`OtlpHttpFanOut::reap_on_config_change`] when an exporter leaves it or
/// is disabled.
///
/// NOTE: the type name is historical — it drove only `otlp_http` originally
/// and now fans out all kinds. A rename to `ExporterFanOut` (plus the
/// `ProxyState::otlp_fan_out` field) is a mechanical, behaviour-preserving
/// follow-up kept out of this change to avoid churning every call site.
#[derive(Clone)]
pub struct OtlpHttpFanOut {
    inner: Arc<FanOutInner>,
}

struct FanOutInner {
    /// Per-exporter delivery pipelines (one batched worker each).
    exporters: ExporterPipelines,
    /// Shared HTTP client handed to every sink (connection-pool reuse).
    client: reqwest::Client,
    /// The published snapshot, once [`OtlpHttpFanOut::reap_on_config_change`]
    /// runs: a pipeline starts only for an exporter it still holds enabled,
    /// so a request carrying an older snapshot cannot restart one the reaper
    /// has stopped.
    published: std::sync::OnceLock<SnapshotHandle<AibpSnapshot>>,
    /// The resource `service.name` every OTLP export carries, once
    /// [`OtlpHttpFanOut::set_service_name`] hands it over.
    service_name: std::sync::OnceLock<String>,
}

/// Delivery tuning for otlp exporter pipelines. A short flush keeps a
/// single-request span visible quickly (the old fan-out posted each event
/// immediately); batching + retry + drop accounting come from the pipeline.
fn exporter_pipeline_config() -> PipelineConfig {
    PipelineConfig {
        flush_interval: Duration::from_secs(1),
        ..PipelineConfig::default()
    }
}

impl OtlpHttpFanOut {
    pub fn new() -> Self {
        Self::build(None)
    }

    /// As [`Self::new`], emitting the per-exporter fan-out drop and
    /// failure counters on `metrics`. Without it the fan-out still runs
    /// and still accounts drops in [`SinkStatsSnapshot`] — but nothing
    /// reaches `GET /metrics`, which is the gap #1060 names.
    pub fn with_metrics(metrics: Metrics) -> Self {
        Self::build(Some(metrics))
    }

    fn build(metrics: Option<Metrics>) -> Self {
        let client = aibp_gateway::client_builder()
            .timeout(REQUEST_TIMEOUT)
            .user_agent(format!("aibp-dp/{}", &*aibp_core::BUILD_VERSION))
            .build()
            // The client builder only fails on illegal TLS roots; the
            // default config is always valid.
            .expect("reqwest::Client default config is valid");
        Self {
            inner: Arc::new(FanOutInner {
                exporters: {
                    let p = ExporterPipelines::new(exporter_pipeline_config());
                    match metrics {
                        Some(m) => p.with_metrics(m),
                        None => p,
                    }
                },
                client,
                published: std::sync::OnceLock::new(),
                service_name: std::sync::OnceLock::new(),
            }),
        }
    }

    /// Name the service OTLP exports report as `service.name` — the
    /// gateway's `observability.service_name`. Called once at boot, before
    /// any exporter pipeline starts; a later call is ignored.
    pub fn set_service_name(&self, name: &str) {
        let _ = self.inner.service_name.set(name.to_string());
    }

    /// Whether a pipeline may start for exporter `name`: the published
    /// snapshot still has it enabled (always, before the reaper runs).
    fn admits(&self, name: &str) -> bool {
        self.inner.published.get().is_none_or(|snapshot| {
            snapshot
                .load()
                .observability_exporters
                .entries()
                .iter()
                .any(|e| e.value.enabled && e.value.name == name)
        })
    }

    /// Fan one event out to every enabled exporter, dispatched per kind and
    /// enqueued into that exporter's pipeline (lazily started on first
    /// sighting). The pipeline owns batching / retry / backpressure; enqueue is
    /// non-blocking, so this never blocks the request hot path. Empty list =
    /// cheap no-op.
    ///
    /// `content` is the request's captured prompt/response, or `None` when the
    /// handler captured none (the default). It is attached ONLY to an
    /// `aliyun_sls`, `datadog`, or `otlp_http` exporter whose
    /// `content_mode = full`; every other exporter — and the CP telemetry
    /// path, which is not in this loop — receives the shared metadata-only
    /// record, so prompt/response can never leak there.
    ///
    /// `trace` is the event's span snapshot (AIBP-Cloud#1279) — ids and
    /// boundaries frozen at emission time by the request's trace bundle.
    /// It rides every record unchanged (`SinkRecord::trace` is
    /// serde-skipped, so only the OTLP encoder reads it), which is what
    /// makes span ids byte-identical across delivery retries and across
    /// exporters. `None` (a caller predating the bundle, or a synthetic
    /// event) falls back to the legacy single-span encoding.
    ///
    /// `facts` are the event's export-only span facts — request parameters,
    /// the dispatched upstream, the inbound HTTP request — which never join
    /// the usage-event wire.
    pub fn fan_out<'a, I>(
        &self,
        event: &UsageEvent,
        content: Option<&CapturedContent>,
        trace: Option<&crate::trace::TraceEmission>,
        facts: Option<&Arc<crate::genai::SpanFacts>>,
        exporters: I,
    ) where
        I: IntoIterator<Item = &'a ObservabilityExporter>,
    {
        let settled;
        let event = match event.settled_cache_creation_ttl() {
            ttl if ttl == event.cache_creation_ttl => event,
            ttl => {
                settled = UsageEvent {
                    cache_creation_ttl: ttl,
                    ..event.clone()
                };
                &settled
            }
        };
        // The shared metadata-only record, built once on first sighting and
        // reused by every exporter that does not capture content.
        let mut metadata_record: Option<Arc<SinkRecord>> = None;
        for exp in exporters {
            if !exp.enabled {
                continue;
            }

            // Dispatch on kind: each arm fingerprints its delivery-relevant
            // config (so a dashboard edit rebuilds the pipeline) and lazily
            // builds the matching sink. All kinds share one `ExporterPipelines`
            // manager and the pooled client. A new `ExporterKind` variant
            // makes this `match` non-exhaustive — a compile-time prompt to wire
            // its sink here.
            let client = self.inner.client.clone();
            let handle = match &exp.kind {
                ExporterKind::OtlpHttp(cfg) => {
                    // Per-request sampling (#519 B.2), decided here — before
                    // any pipeline work — so an unsampled request enqueues
                    // nothing for THIS exporter (other exporters in the loop
                    // still see the event). Deterministic on `request_id`, so
                    // every attempt span of one request drops or ships
                    // together.
                    if !otlp_should_sample(cfg.sample_rate, &event.request_id) {
                        continue;
                    }
                    let fingerprint = fingerprint_otlp(cfg);
                    let name = exp.name.clone();
                    let endpoint = cfg.endpoint.clone();
                    let headers = cfg.headers.clone();
                    let service_name = self
                        .inner
                        .service_name
                        .get()
                        .cloned()
                        .unwrap_or_else(|| DEFAULT_SERVICE_NAME.to_string());
                    self.inner.exporters.get_or_create_if(
                        &exp.name,
                        fingerprint,
                        || self.admits(&exp.name),
                        move || {
                            Arc::new(
                                OtlpSink::new(name, endpoint, headers, client)
                                    .with_service_name(service_name),
                            ) as Arc<dyn ObservabilitySink>
                        },
                    )
                }
                ExporterKind::AliyunSls(cfg) => {
                    let fingerprint = fingerprint_sls(cfg);
                    let name = exp.name.clone();
                    let cfg = cfg.clone();
                    self.inner.exporters.get_or_create_if(
                        &exp.name,
                        fingerprint,
                        || self.admits(&exp.name),
                        move || {
                            // Resolve the AccessKey from the DP's local env at
                            // build time (the key never rode the kine path).
                            // Missing creds → empty key → SLS 401 surfaces as a
                            // delivery-health auth error, not a silent drop.
                            let (ak_id, ak_secret) =
                                resolve_sls_credential(&cfg.credential_ref).unwrap_or_default();
                            Arc::new(AliyunSlsSink::new(
                                name,
                                &cfg.endpoint,
                                &cfg.project,
                                &cfg.logstore,
                                ak_id,
                                ak_secret,
                                client,
                            )) as Arc<dyn ObservabilitySink>
                        },
                    )
                }
                ExporterKind::ObjectStore(cfg) => {
                    let fingerprint = fingerprint_object_store(cfg);
                    let name = exp.name.clone();
                    let cfg = cfg.clone();
                    self.inner.exporters.get_or_create_if(
                        &exp.name,
                        fingerprint,
                        || self.admits(&exp.name),
                        move || {
                            // Resolve cloud creds from the DP's local env and
                            // build the backend at build time. Missing creds or
                            // an un-buildable backend yield a sink that reports
                            // the reason via delivery health (never a silent
                            // drop) — mirroring the SLS path.
                            build_object_store_sink(name, &cfg)
                        },
                    )
                }
                ExporterKind::Datadog(cfg) => {
                    let fingerprint = fingerprint_datadog(cfg);
                    let name = exp.name.clone();
                    let cfg = cfg.clone();
                    self.inner.exporters.get_or_create_if(
                        &exp.name,
                        fingerprint,
                        || self.admits(&exp.name),
                        move || {
                            // Resolve the Datadog API key from the DP's local
                            // env at build time (the key never rode the kine
                            // path). Missing key → empty → Datadog 403 surfaces
                            // as a delivery-health auth error, not a silent drop
                            // — mirroring the SLS path.
                            let api_key =
                                resolve_datadog_credential(&cfg.credential_ref).unwrap_or_default();
                            Arc::new(DatadogSink::new(
                                name,
                                &cfg.site,
                                api_key,
                                &cfg.ddsource,
                                &cfg.tags,
                                &cfg.service,
                                client,
                            )) as Arc<dyn ObservabilitySink>
                        },
                    )
                }
            };

            // The exporter left the published snapshot after this request
            // loaded its own: its pipeline stays stopped.
            let Some(handle) = handle else { continue };

            // A content-bearing record for an SLS exporter that opted into
            // full capture (and only when the handler captured content); the
            // shared metadata-only record for everyone else.
            // Each exporter sees only the headers in its own lists, so one
            // that selects any gets a record of its own.
            let selects_headers =
                !exp.request_headers.is_empty() || !exp.upstream_response_headers.is_empty();
            let record = content_record(&exp.kind, event, content, trace, facts)
                .map(|record| {
                    if selects_headers {
                        Arc::new(Arc::unwrap_or_clone(record).with_exporter_headers(
                            &exp.request_headers,
                            &exp.upstream_response_headers,
                        ))
                    } else {
                        record
                    }
                })
                .unwrap_or_else(|| {
                    if selects_headers {
                        return Arc::new(
                            SinkRecord::metadata_only(event.clone())
                                .with_trace(trace.cloned())
                                .with_facts(facts.cloned())
                                .with_exporter_headers(
                                    &exp.request_headers,
                                    &exp.upstream_response_headers,
                                ),
                        );
                    }
                    Arc::clone(metadata_record.get_or_insert_with(|| {
                        Arc::new(
                            SinkRecord::metadata_only(event.clone())
                                .with_trace(trace.cloned())
                                .with_facts(facts.cloned()),
                        )
                    }))
                });
            handle.try_enqueue(record);
        }
    }

    /// Stop pipelines for exporters no longer present in `live` (the current
    /// snapshot's enabled exporter names, across all kinds).
    pub fn gc(&self, live: &std::collections::HashSet<String>) {
        self.inner.exporters.retain(live);
    }

    /// Stop the pipeline of every exporter that was deleted or disabled,
    /// each time a snapshot is published, until `cancel` fires. Without it
    /// the pipeline — task, client, queue — outlives its exporter for the
    /// life of the process (#954).
    ///
    /// Driven by the publish rather than by traffic or a timer: a deleted
    /// exporter is by definition one no request will touch again. It keys
    /// on the exporter table's generation, so a write to any other
    /// collection costs one comparison. Stopping only signals the worker,
    /// wherever it runs — under `proxy.thread_per_core` a pipeline lives on
    /// the worker runtime whose request first saw the exporter, not on the
    /// runtime running this loop.
    pub async fn reap_on_config_change(
        self,
        snapshot: SnapshotHandle<AibpSnapshot>,
        mut cancel: tokio::sync::watch::Receiver<bool>,
    ) {
        let _ = self.inner.published.set(snapshot.clone());
        let mut published = snapshot.subscribe();
        let mut reaped = None;
        loop {
            if *cancel.borrow() {
                return;
            }
            let snap = snapshot.load();
            let generation = snap.observability_exporters.generation();
            if reaped != Some(generation) {
                let live = snap
                    .observability_exporters
                    .entries()
                    .iter()
                    .filter(|e| e.value.enabled)
                    .map(|e| e.value.name.clone())
                    .collect();
                self.gc(&live);
                reaped = Some(generation);
            }
            tokio::select! {
                changed = published.changed() => if changed.is_err() { return },
                changed = cancel.changed() => if changed.is_err() { return },
            }
        }
    }

    /// Per-exporter delivery counters, keyed by exporter name. Read by the
    /// managed-mode heartbeat to report `exporter_health` to cp-api
    /// (#519 D.2). Counters are per-pipeline: a reconfigured exporter gets
    /// a rebuilt pipeline, so its counters reset — consumers must treat
    /// them as resettable.
    pub fn exporter_stats(&self) -> std::collections::HashMap<String, SinkStatsSnapshot> {
        self.inner.exporters.stats()
    }

    /// Records queued per exporter, keyed by exporter name.
    pub fn exporter_queue_depths(&self) -> Vec<(String, u64)> {
        self.inner.exporters.queue_depths()
    }

    /// Drain every exporter pipeline at graceful shutdown.
    pub async fn shutdown(&self) {
        self.inner.exporters.shutdown().await;
    }
}

impl Default for OtlpHttpFanOut {
    fn default() -> Self {
        Self::new()
    }
}

/// Hash an `otlp_http` exporter's delivery-relevant config. A change to any
/// field — endpoint, headers, or the #519 B.2 knobs (sample_rate / content
/// config) — yields a new fingerprint, so the manager rebuilds the exporter's
/// pipeline against the edited config. `sample_rate` hashes by bit pattern
/// (`f64` has no `Hash`); the schema bounds it to finite 0.0–1.0, where bit
/// equality is value equality.
fn fingerprint_otlp(cfg: &OtlpHttpConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    cfg.endpoint.hash(&mut hasher);
    cfg.headers.hash(&mut hasher);
    cfg.sample_rate.map(f64::to_bits).hash(&mut hasher);
    cfg.content_mode.hash(&mut hasher);
    cfg.content_max_bytes.hash(&mut hasher);
    hasher.finish()
}

/// Granularity of the sampling decision: rates are compared at 1/10_000
/// (0.01%) resolution, plenty for an operator-facing percentage knob.
const SAMPLE_PRECISION: u64 = 10_000;

/// Salt mixed into the sampling hash, drawn once per process.
///
/// Without it the bucket is a pure function of `request_id` — and since
/// AIBP-Cloud#1288 the caller may choose that id. A caller could then grind
/// FNV-1a (which is trivially cheap) for ids that land outside the configured
/// bucket and make its own traffic invisible to a sampled exporter, or inside
/// it to force itself into every trace. The salt is not caller-observable, so
/// the bucket is no longer predictable off the wire.
static SAMPLE_SALT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

fn sample_salt() -> u64 {
    *SAMPLE_SALT.get_or_init(|| uuid::Uuid::new_v4().as_u128() as u64)
}

/// Per-request sampling decision for an `otlp_http` exporter. `rate` is the
/// exporter's `sample_rate` (`None` = 1.0, the pre-knob default).
///
/// No clock: the request's `request_id` is hashed (FNV-1a 64) together with a
/// per-process salt into a bucket in `0..SAMPLE_PRECISION`, and the request is
/// sampled when the bucket falls below `rate × SAMPLE_PRECISION`. Within a
/// process the same id always gets the same decision, so the per-attempt
/// events of one request (#655, which share `request_id`) are exported
/// all-or-nothing — they are emitted by the process that served the request,
/// which is the only place that guarantee is needed.
///
/// Replicas therefore sample different subsets, and a restart reshuffles.
/// That is the deliberate cost of the salt (see [`SAMPLE_SALT`]); the property
/// it replaces — every replica choosing the identical set — only had meaning
/// when ids were gateway-minted UUIDs that could not repeat across replicas.
///
/// Note this samples per REQUEST, not per caller: a caller that reuses one id
/// across many requests still gets one decision for all of them, so a heavily
/// id-reusing client can skew what fraction of total traffic an exporter sees.
fn otlp_should_sample(rate: Option<f64>, request_id: &str) -> bool {
    let rate = rate.unwrap_or(1.0);
    if rate >= 1.0 {
        return true;
    }
    if rate <= 0.0 {
        return false;
    }
    let threshold = (rate * SAMPLE_PRECISION as f64).round() as u64;
    let mut salted = [0u8; 8].to_vec();
    salted.copy_from_slice(&sample_salt().to_le_bytes());
    salted.extend_from_slice(request_id.as_bytes());
    fnv1a_64(&salted) % SAMPLE_PRECISION < threshold
}

/// FNV-1a 64-bit — implemented inline (a fold over two constants) so the
/// sampling hash is under our control and documented, rather than tied to
/// `DefaultHasher`'s unspecified algorithm or a `rand` dependency.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    bytes.iter().fold(OFFSET_BASIS, |hash, b| {
        (hash ^ u64::from(*b)).wrapping_mul(PRIME)
    })
}

/// Hash an `aliyun_sls` exporter's delivery-relevant config. The fingerprint
/// covers only kine-visible fields (endpoint / project / logstore /
/// credential_ref), never the resolved AccessKey — rotating the secret under
/// the *same* reference therefore takes effect on the next DP restart, not
/// live. A ref change does rebuild the pipeline.
fn fingerprint_sls(cfg: &AliyunSlsConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    cfg.endpoint.hash(&mut hasher);
    cfg.project.hash(&mut hasher);
    cfg.logstore.hash(&mut hasher);
    cfg.credential_ref.hash(&mut hasher);
    hasher.finish()
}

/// The content-bearing [`SinkRecord`] for one exporter, or `None` to fall back
/// to the shared metadata-only record.
///
/// Content is attached ONLY to an `aliyun_sls`, `datadog`, OR `otlp_http`
/// exporter whose `content_mode = full`, and ONLY when the handler captured
/// content — every other exporter (and the CP telemetry path, which never
/// enters the fan-out) gets metadata only. The captured prompt/response are
/// truncated to the exporter's `content_max_bytes`, ORing in any truncation
/// the handler already applied at capture time.
fn content_record(
    kind: &ExporterKind,
    event: &UsageEvent,
    content: Option<&CapturedContent>,
    trace: Option<&crate::trace::TraceEmission>,
    facts: Option<&Arc<crate::genai::SpanFacts>>,
) -> Option<Arc<SinkRecord>> {
    // The exporters that opt into full content capture share the
    // `SlsContentMode` model; pull each one's (mode, cap). Any other kind
    // never carries content, so prompt/response can't leak into it.
    let (mode, max_bytes) = match kind {
        ExporterKind::AliyunSls(cfg) => (cfg.content_mode, cfg.content_max_bytes),
        ExporterKind::Datadog(cfg) => (cfg.content_mode, cfg.content_max_bytes),
        ExporterKind::OtlpHttp(cfg) => (cfg.content_mode, cfg.content_max_bytes),
        _ => return None,
    };
    if mode != SlsContentMode::Full {
        return None;
    }
    let captured = content?;
    let mut sc = SinkContent::capture(&captured.prompt, &captured.response, max_bytes as usize);
    sc.truncated = sc.truncated || captured.truncated;
    sc.prompt_truncated = sc.prompt_truncated || captured.prompt_truncated;
    sc.response_truncated = sc.response_truncated || captured.response_truncated;
    sc.output = captured.output.clone();
    Some(Arc::new(
        SinkRecord::metadata_only(event.clone())
            .with_content(sc)
            .with_trace(trace.cloned())
            .with_facts(facts.cloned()),
    ))
}

/// The largest `content_max_bytes` among the env's enabled exporters that
/// capture full content, or `None` if none do.
///
/// A request handler calls this BEFORE doing any capture work: `None` means no
/// exporter wants prompt/response, so the handler skips capture entirely (no
/// body clone, no stream accumulation — zero hot-path cost). `Some(cap)` is the
/// bound the handler caps its capture at; each exporter then re-truncates to
/// its own (≤ cap) limit at delivery.
pub fn content_capture_cap<'a>(
    exporters: impl IntoIterator<Item = &'a ObservabilityExporter>,
) -> Option<u32> {
    exporters
        .into_iter()
        .filter(|e| e.enabled)
        .filter_map(|e| match &e.kind {
            ExporterKind::AliyunSls(cfg) if cfg.content_mode == SlsContentMode::Full => {
                Some(cfg.content_max_bytes)
            }
            ExporterKind::Datadog(cfg) if cfg.content_mode == SlsContentMode::Full => {
                Some(cfg.content_max_bytes)
            }
            ExporterKind::OtlpHttp(cfg) if cfg.content_mode == SlsContentMode::Full => {
                Some(cfg.content_max_bytes)
            }
            _ => None,
        })
        .max()
}

/// Hash an `object_store` exporter's delivery-relevant config. Covers only
/// kine-visible fields (provider / bucket / prefix / region / endpoint /
/// compression / credential_ref), never the resolved cloud key — rotating the
/// secret under the *same* reference therefore takes effect on the next DP
/// restart, not live. Any field change rebuilds the pipeline.
fn fingerprint_object_store(cfg: &ObjectStoreConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    cfg.provider.hash(&mut hasher);
    cfg.bucket.hash(&mut hasher);
    cfg.prefix.hash(&mut hasher);
    cfg.region.hash(&mut hasher);
    cfg.endpoint.hash(&mut hasher);
    cfg.compression.hash(&mut hasher);
    cfg.credential_ref.hash(&mut hasher);
    hasher.finish()
}

/// Hash a `datadog` exporter's delivery-relevant config. Covers only
/// kine-visible fields (site / credential_ref / service / ddsource / tags /
/// content config), never the resolved API key — rotating the secret under the
/// *same* reference therefore takes effect on the next DP restart, not live. A
/// ref change (or any other field change) rebuilds the pipeline.
fn fingerprint_datadog(cfg: &DatadogConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    cfg.site.hash(&mut hasher);
    cfg.credential_ref.hash(&mut hasher);
    cfg.service.hash(&mut hasher);
    cfg.ddsource.hash(&mut hasher);
    cfg.tags.hash(&mut hasher);
    cfg.content_mode.hash(&mut hasher);
    cfg.content_max_bytes.hash(&mut hasher);
    hasher.finish()
}

/// An [`ObservabilitySink`] over the OTLP/HTTP-JSON traces protocol — the
/// same wire shape as [`OtlpHttpFanOut`], but driven by the shared
/// [`crate::sink::SinkPipeline`] (batched, retried, backpressured) rather
/// than a per-event fire-and-forget spawn. One instance per configured
/// `otlp_http` exporter.
pub struct OtlpSink {
    name: String,
    endpoint: String,
    headers: BTreeMap<String, String>,
    client: reqwest::Client,
    service_name: String,
}

impl OtlpSink {
    /// Build a sink for one exporter. The `client` is shared across sinks so
    /// connection pools and TLS sessions are reused.
    pub fn new(
        name: impl Into<String>,
        endpoint: impl Into<String>,
        headers: BTreeMap<String, String>,
        client: reqwest::Client,
    ) -> Self {
        Self {
            name: name.into(),
            endpoint: endpoint.into(),
            headers,
            client,
            service_name: DEFAULT_SERVICE_NAME.to_string(),
        }
    }

    /// The resource `service.name` this sink's exports report.
    pub fn with_service_name(mut self, service_name: String) -> Self {
        self.service_name = service_name;
        self
    }
}

#[async_trait]
impl ObservabilitySink for OtlpSink {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> SinkCapabilities {
        SinkCapabilities {
            idempotency: IdempotencyScheme::None,
            ordering: OrderingScope::None,
            batch_unit: BatchUnit::Records,
            // OTLP spans are small and receivers accept large payloads; the
            // sink does not split by bytes, so no pipeline-enforced ceiling.
            max_batch_bytes: None,
            supports_partial_batch: false,
            supports_streaming_ingest: false,
        }
    }

    async fn append_batch(&self, batch: &EventBatch, _marker: &IdempotencyMarker) -> SinkResult {
        if batch.is_empty() {
            return Ok(SinkAck::default());
        }
        // One export request carrying every record's spans — one POST, one
        // atomic retry unit (vs. the per-event fan-out's N spawns).
        let spans: Vec<Value> = batch
            .records
            .iter()
            .flat_map(|record| build_otlp_spans(record, &self.name))
            .collect();
        let body = otlp_export_request(spans, &self.service_name);
        let bytes = serde_json::to_vec(&body)
            .map_err(|e| SinkError::Permanent(format!("otlp encode: {e}")))?;

        let mut req = self
            .client
            .post(&self.endpoint)
            .header("Content-Type", "application/json")
            .body(bytes);
        for (key, value) in &self.headers {
            req = req.header(key, value);
        }

        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    return Ok(SinkAck {
                        accepted: batch.len(),
                        ..SinkAck::default()
                    });
                }
                let retry_after = crate::sink::retry_after_of(status, resp.headers());
                let text = resp.text().await.unwrap_or_default();
                let detail = format!(
                    "HTTP {}: {}",
                    status,
                    text.chars().take(200).collect::<String>()
                );
                // 5xx / 408 / 429 are worth retrying; other 4xx are
                // config/auth/payload errors that will fail identically.
                Err(crate::sink::http_status_error(status, retry_after, detail))
            }
            // Connect / DNS / timeout — transient by nature. reqwest's
            // Display hides the cause in `source()` — chain it.
            Err(e) => Err(SinkError::Transient(format!(
                "POST {}: {}",
                self.endpoint,
                crate::sink::error_chain(&e)
            ))),
        }
    }

    async fn healthcheck(&self) -> SinkHealth {
        // A real connectivity probe (and the control-plane "test connection"
        // affordance) lands with the health/metrics surface; until then a
        // sink reports healthy and its delivery errors surface via
        // `SinkStats::last_error`.
        SinkHealth::healthy()
    }

    fn error_redactor(&self) -> ErrorRedactor {
        self.headers
            .values()
            .fold(ErrorRedactor::default(), |r, value| {
                // A receiver may quote only the credential of `<scheme> <credential>`.
                let credential = value.trim().rsplit_once(' ').map_or("", |(_, c)| c).trim();
                // Only an auth-shaped value splits; `team a` must not make
                // every `a` in the error a secret.
                let credential = if credential.len() >= 8 {
                    credential
                } else {
                    ""
                };
                r.secret(value).secret(credential)
            })
    }
}

/// Encode a record without a trace snapshot as one CLIENT span: a caller that
/// predates the request trace bundle, or a usage row with no live request
/// behind it (the background batch-completion accounting).
///
/// Attribute names follow the OpenTelemetry GenAI semantic conventions
/// (semantic-conventions v1.41.1, `docs/gen-ai/gen-ai-spans.md`). Being the
/// only span, it also carries the inbound-request attributes a SERVER span
/// would otherwise hold.
fn build_otlp_span(record: &SinkRecord, exporter_name: &str) -> Value {
    let event = &record.usage;
    let trace_id = random_trace_id();
    let span_id = random_span_id();

    // The DP records `occurred_at` as RFC 3339; convert to nanos.
    // On parse failure (shouldn't happen in practice) fall back to
    // "now" so the span isn't silently dropped.
    let end_unix_nano =
        parse_rfc3339_to_unix_nano(&event.occurred_at).unwrap_or_else(now_unix_nano);
    // The span represents this ATTEMPT, so its duration is the
    // attempt-scoped upstream latency (the request-scoped
    // `downstream_latency_ms` rides along as an attribute instead).
    let latency_nanos = (event.upstream_latency_ms as u128).saturating_mul(1_000_000);
    let start_unix_nano = end_unix_nano.saturating_sub(latency_nanos);

    let mut attributes = event_attributes(record, exporter_name);
    merge_attributes(&mut attributes, inbound_request_attributes(record));
    let error = client_error_type(event);
    if let Some(error_type) = &error {
        attributes.push(attr_string("error.type", error_type));
    }
    let mut span = json!({
        "traceId": trace_id,
        "spanId":  span_id,
        "name":    operation_span_name(record),
        // SPAN_KIND_CLIENT: the gateway is the client of a remote model,
        // agent or MCP server.
        "kind":    3,
        "startTimeUnixNano": start_unix_nano.to_string(),
        "endTimeUnixNano":   end_unix_nano.to_string(),
        "attributes": attributes,
    });
    if error.is_some() {
        span["status"] = json!({ "code": STATUS_ERROR });
    }
    span
}

/// OTLP `Status.code` for a failed operation. A successful one leaves the
/// status unset, which the recording-errors convention requires.
const STATUS_ERROR: i64 = 2;

/// Encode one sink record into its OTLP span set.
///
/// A record carrying a [`crate::trace::TraceEmission`] (AIBP-Cloud#1279)
/// yields the request's span hierarchy — SERVER → logical CLIENT → attempt
/// CLIENT — with ids and nanosecond boundaries frozen at emission time, so
/// a delivery retry re-encodes byte-identical spans and every exporter
/// agrees on the trace. A record without one falls back to the single span
/// of [`build_otlp_span`].
///
/// Which span says what:
///
/// - The **carrier** (the attempt span when present, else the logical span,
///   else SERVER) is the GenAI operation span: it alone carries the
///   `gen_ai.*` attributes, the usage and the captured content, so a backend
///   that turns GenAI spans into model calls counts each attempt once.
/// - The **SERVER** span follows the HTTP server conventions: its name is
///   `{method} {route}`, it carries the inbound request's attributes, and a
///   4xx leaves its status unset.
/// - A **logical** span that is not the carrier groups the attempts and
///   carries only the joining `aibp.*` keys — no `gen_ai.*`, which would
///   make it read as a second model call.
fn build_otlp_spans(record: &SinkRecord, exporter_name: &str) -> Vec<Value> {
    use crate::trace::SpanRole;

    let Some(trace) = &record.trace else {
        return vec![build_otlp_span(record, exporter_name)];
    };
    let event = &record.usage;
    let trace_id = trace.trace_id.to_hex();
    let carrier = trace.carrier_role();
    let operation_name = operation_span_name(record);
    trace
        .spans
        .iter()
        .map(|span| {
            let is_carrier = Some(span.role) == carrier;
            let (name, kind, mut attributes, error) = match span.role {
                SpanRole::Server => {
                    let mut attributes = server_attributes(record, exporter_name);
                    if is_carrier {
                        // A cache hit, a refusal or a pre-dispatch error:
                        // the request's only span, so it carries the event.
                        let mut merged = event_attributes(record, exporter_name);
                        merge_attributes(&mut merged, attributes);
                        attributes = merged;
                    }
                    (
                        server_span_name(record),
                        2,
                        attributes,
                        server_error_type(event),
                    )
                }
                SpanRole::Logical | SpanRole::Attempt => {
                    let attributes = if is_carrier {
                        event_attributes(record, exporter_name)
                    } else {
                        joining_attributes(event, exporter_name)
                    };
                    (
                        operation_name.clone(),
                        3,
                        attributes,
                        client_error_type(event),
                    )
                }
            };
            if let Some(error_type) = &error {
                attributes.push(attr_string("error.type", error_type));
            }
            let mut json = json!({
                "traceId": trace_id,
                "spanId": span.span_id.to_hex(),
                "name": name,
                "kind": kind,
                "startTimeUnixNano": span.start_unix_nano.to_string(),
                "endTimeUnixNano": span.end_unix_nano.to_string(),
                "attributes": attributes,
                "flags": span_flags(span, trace),
            });
            if error.is_some() {
                json["status"] = json!({ "code": STATUS_ERROR });
            }
            if let Some(parent) = span.parent_span_id {
                json["parentSpanId"] = Value::String(parent.to_hex());
            }
            // The caller's tracestate belongs to the propagated context;
            // it rides the SERVER span, the one that continues it.
            if span.role == SpanRole::Server {
                if let Some(state) = &trace.tracestate {
                    json["traceState"] = Value::String(state.clone());
                }
            }
            json
        })
        .collect()
}

/// OTLP span `flags` (uint32): the low byte is the span's W3C trace-flags
/// — always `sampled`, since encoding IS the export decision, plus the
/// inbound octet's `random` bit (0x02) on a SERVER span continuing a
/// remote trace — and `HAS_IS_REMOTE` (bit 8) on every span, with
/// `IS_REMOTE` (bit 9) on a SERVER span whose parent arrived over the
/// wire in `traceparent`.
fn span_flags(span: &crate::trace::SpanEmit, trace: &crate::trace::TraceEmission) -> u32 {
    const SAMPLED: u32 = 0x01;
    const W3C_RANDOM: u32 = 0x02;
    const HAS_IS_REMOTE: u32 = 0x100;
    const IS_REMOTE: u32 = 0x200;
    let remote = span.role == crate::trace::SpanRole::Server
        && span.parent_span_id.is_some()
        && trace.remote_flags.is_some();
    let mut flags = SAMPLED | HAS_IS_REMOTE;
    if remote {
        flags |= IS_REMOTE;
        // The random bit describes the trace id, which the remote parent
        // minted — preserve its claim; never invent it for local roots.
        flags |= u32::from(trace.remote_flags.unwrap_or(0)) & W3C_RANDOM;
    }
    flags
}

/// `error.type` of a CLIENT span, or `None` when the operation did not
/// fail. Any status outside 1xx–3xx is a failure, except 499: a caller
/// that hung up cancelled the call on purpose, which the conventions say
/// not to record as an error.
fn client_error_type(event: &UsageEvent) -> Option<String> {
    let status = event.status_code;
    if status < 400 || status == CLIENT_CLOSED_REQUEST {
        return None;
    }
    Some(error_type_value(event))
}

/// `error.type` of the SERVER span: only a 5xx is the server's own failure;
/// a 4xx leaves a SERVER span's status unset (HTTP span status rules).
fn server_error_type(event: &UsageEvent) -> Option<String> {
    (event.status_code >= 500).then(|| error_type_value(event))
}

/// The gateway's own bounded error class when it named one, else the
/// status code as a string — both values the conventions allow.
fn error_type_value(event: &UsageEvent) -> String {
    if event.error_class.is_empty() {
        event.status_code.to_string()
    } else {
        event.error_class.clone()
    }
}

/// `gen_ai.operation.name` for this event: the conventions' value where one
/// applies, else the gateway's own operation, verbatim. `None` only for an
/// event that carries no operation at all.
fn genai_operation_name(event: &UsageEvent) -> Option<&str> {
    if is_a2a(event) {
        return Some("invoke_agent");
    }
    if is_mcp(event) {
        return Some("execute_tool");
    }
    match event.operation.as_str() {
        "chat" | "messages" | "responses" => Some("chat"),
        "completions" => Some("text_completion"),
        "embeddings" => Some("embeddings"),
        "" => None,
        other => Some(other),
    }
}

fn is_a2a(event: &UsageEvent) -> bool {
    event.operation == "a2a" || event.inbound_protocol == "a2a"
}

/// The JSON-RPC method of every MCP call the gateway records: usage is
/// emitted for tool calls only.
const MCP_TOOL_CALL_METHOD: &str = "tools/call";

/// Longest target this will append to a span name.
///
/// An A2A agent name is a registered resource, but an MCP tool name is the
/// caller's own `tools/call` `params.name` and is recorded before the tool is
/// known to exist — including on the quota-rejection path, which emits without
/// ever contacting an upstream. A trace backend indexes span names and most
/// derive RED metrics from them, so the one field a caller picks freely is
/// bounded before it gets there.
const MAX_SPAN_NAME_TARGET: usize = 64;

/// The name of the GenAI operation span (and of a logical span grouping its
/// attempts): `{operation} {target}`, where the target is the model the
/// request was made to, the agent invoked, or the passthrough route, and
/// MCP's own `{mcp.method.name} {gen_ai.tool.name}`. A target that is absent
/// or outside [`MAX_SPAN_NAME_TARGET`] leaves the bare operation, which the
/// conventions name as the fallback.
fn operation_span_name(record: &SinkRecord) -> String {
    let event = &record.usage;
    let (operation, target) = if is_mcp(event) {
        (MCP_TOOL_CALL_METHOD, event.mcp_tool_name.as_str())
    } else if is_a2a(event) {
        ("invoke_agent", event.a2a_agent_name.as_str())
    } else {
        let operation = genai_operation_name(event).unwrap_or("unknown");
        let target = if event.inbound_protocol == "passthrough" {
            event.passthrough_route_name.as_str()
        } else {
