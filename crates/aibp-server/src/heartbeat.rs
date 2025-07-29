//! Periodic `POST /dp/heartbeat` so cp-api knows the DP is alive.
//!
//! Protocol (prd-09a §9A.7.2 + §9A.10A.3): the DP authenticates via
//! its mTLS client certificate. cp-api reads the peer cert SAN URI
//! (`x-aibp://env/<env_id>/dp/<dp_id>`) to derive the *credential*
//! identity — there is no `Authorization` header on the v3 wire. The
//! body still carries `{ dp_id, uptime_seconds, version }` for
//! diagnostics and to keep parity with the legacy log shape.
//!
//! The cert's `dp_id` is a credential, not a runtime identity: every
//! replica deployed from the same bundle (k8s Deployment mounting one
//! Secret) presents the same `dp_id`. So each process additionally
//! reports a per-boot `instance_id` (UUID v4) plus its `hostname`,
//! letting cp-api track replicas individually instead of collapsing
//! them into one last-writer-wins row (#592).
//!
//! Shape:
//!   - spawned once from `main` after registration / bundle-on-disk
//!     load is complete
//!   - ticks at the interval returned by the register response
//!     (default 15s)
//!   - individual heartbeats fail fast on network errors; the ticker
//!     keeps running so a transient outage doesn't stop the DP from
//!     being seen when the CP comes back
//!   - cancelled via the shared `watch::Receiver<bool>` so graceful
//!     shutdown doesn't leave an in-flight request dangling

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aibp_core::ConfigRejectionSnapshot;
use aibp_etcd::loader::PartialCompatEntry;
use aibp_obs::SinkStatsSnapshot;
use anyhow::{anyhow, Context};
use serde::Serialize;
use tokio::sync::watch;

/// Cheap clonable callback the heartbeat invokes once per tick to pull
/// the supervisor's most recent loader rejections. Returning a clone
/// (not borrowing) lets the heartbeat send the list over the wire
/// without holding the supervisor's lock across the HTTP call.
///
/// Pre-fix the loader logged a warning and silently moved on. Customers
/// who saved an invalid resource in the dashboard saw "Saved" but the
/// DP dropped the row — no signal back. See issue #115.
pub type RejectionFetcher = Arc<dyn Fn() -> Vec<ConfigRejectionSnapshot> + Send + Sync>;

/// Per-tick source of the highest etcd/kine revision the watch
/// supervisor has applied to its snapshot (`WatchStatus.revision`).
/// Reported as `applied_revision` so cp-api can compare it against the
/// revision returned when IT wrote a resource through kine and show
/// "propagating…" until the DP catches up (#519 B.3). `0` = the
/// supervisor has not completed its first load yet.
pub type AppliedRevisionFetcher = Arc<dyn Fn() -> i64 + Send + Sync>;

/// Per-tick source of the observability exporters' delivery counters,
/// keyed by exporter name (`OtlpHttpFanOut::exporter_stats`). Reported
/// as `exporter_health` so cp-api can surface silently-failing
/// exporters in the dashboard (#519 D.2). Counters reset when an
/// exporter's pipeline is rebuilt on config change — the CP must treat
/// them as resettable, not lifetime totals.
pub type ExporterHealthFetcher = Arc<dyn Fn() -> HashMap<String, SinkStatsSnapshot> + Send + Sync>;

/// Per-tick source of the applied configuration hash — the sha256 the
/// supervisor computed over the accepted (served) resource set
/// (`ConfigStatus::applied_config_hash`, added in #774). Reported as
/// `config_hash` so cp-api can diff the hash a DP node actually applied
/// against the hash it expects that node to be serving (per-node config
/// verification). Returning `None` (config not applied yet) or leaving
/// the fetcher unwired (tests / managed configs) omits the field, so the
/// legacy body shape is preserved and cp-api's tolerance of its absence
/// is honoured.
pub type ConfigHashFetcher = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// Per-tick source of the supervisor's partially-compatible aggregate:
/// resources served with unknown fields ignored, per (kind, field) with
/// row counts (#871, `Supervisor::recent_partial_compat`). Reported as
/// `partially_compatible_resources` so cp-api can tell an operator
/// "these DPs load your documents but do not enforce field X" — the
/// signal that a fleet is mid-rollout behind a newer control plane.
pub type PartialCompatFetcher = Arc<dyn Fn() -> Vec<PartialCompatEntry> + Send + Sync>;

/// File paths to the on-disk mTLS bundle the heartbeat client presents
/// to cp-api. Same three files written by cert-bundle provisioning and
/// re-used on every subsequent boot when the bundle is already on disk.
///
/// `extra_ca_pem` is an optional second CA bundle the operator points
/// at via `managed.cp_ca_cert_file` — needed in e2e / on-prem
/// deployments where dp-manager's *server* cert is signed by a CA
/// distinct from the cert-manager-issued one (which only signs DP
/// *client* certs). When set, every outbound mTLS client built from
/// this bundle (heartbeat, telemetry) appends it to
/// the verify chain. Production with public-CA certs leaves this
/// `None`.
#[derive(Debug, Clone)]
pub struct MtlsBundle {
    pub ca_cert_path: PathBuf,
    pub client_cert_path: PathBuf,
    pub client_key_path: PathBuf,
    pub extra_ca_pem: Option<Vec<u8>>,
}

/// Path the DP POSTs a heartbeat to, under `managed.cp_base_url`. The
/// telemetry worker derives its URL by swapping it for `/dp/telemetry`.
pub const HEARTBEAT_PATH: &str = "/dp/heartbeat";

/// Build the heartbeat URL from `managed.cp_base_url`.
///
/// Both managed boot paths (fresh provision, persisted bundle) derive
/// it here so they cannot drift, and so a test can exercise the same
/// derivation the binary uses. The base already carries a scheme —
/// `aibp_core::Config` normalises it at load.
pub fn heartbeat_url(cp_base: &str) -> String {
    format!("{}{HEARTBEAT_PATH}", cp_base.trim_end_matches('/'))
}

/// Configuration captured at register time. `url`, `dp_id`, `interval`
/// come from the register response (or are synthesised on bundle-on-disk
/// boots); `mtls` points at the persisted bundle.
#[derive(Clone)]
pub struct HeartbeatConfig {
    pub url: String,
    pub dp_id: String,
    /// Per-boot runtime identity (UUID v4), minted once when the
    /// config is built and stable for the process lifetime. Distinct
    /// from `dp_id`, which is shared by every replica using the same
    /// cert bundle (#592).
    pub instance_id: String,
    /// OS hostname (pod name on k8s, container id on docker). Sent
    /// for display only — `instance_id` is the unique key.
    pub hostname: String,
    pub interval: Duration,
    pub mtls: MtlsBundle,
    /// Optional source of supervisor-reported loader rejections. When
    /// set, every heartbeat includes a `rejected_resources` array so
    /// cp-api can surface "your DP rejected these resources" in the
    /// dashboard. None means the legacy schema (no rejection field) —
    /// kept for tests / managed-mode configs that don't have a
    /// supervisor wired in. See issue #115.
    pub rejection_fetcher: Option<RejectionFetcher>,
    /// Optional source of the supervisor's applied etcd revision.
    /// `None` (tests / no supervisor) reports `applied_revision: 0`,
    /// the same value as "not yet loaded". See #519 B.3.
    pub applied_revision_fetcher: Option<AppliedRevisionFetcher>,
    /// Optional source of per-exporter delivery counters. `None`
    /// reports an empty `exporter_health` array. See #519 D.2.
    pub exporter_health_fetcher: Option<ExporterHealthFetcher>,
    /// Optional source of the supervisor's applied config hash. `None`
    /// (tests / managed-mode configs without a supervisor wired in) omits
    /// `config_hash` from the body — cp-api tolerates its absence. See
    /// #774.
    pub config_hash_fetcher: Option<ConfigHashFetcher>,
    /// Optional source of the supervisor's partially-compatible
    /// aggregate. `None` (tests / no supervisor) omits the field, same
    /// tolerance contract as the other optional fields. See #871.
    pub partial_compat_fetcher: Option<PartialCompatFetcher>,
}

impl std::fmt::Debug for HeartbeatConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeartbeatConfig")
            .field("url", &self.url)
            .field("dp_id", &self.dp_id)
            .field("instance_id", &self.instance_id)
            .field("hostname", &self.hostname)
            .field("interval", &self.interval)
            .field("mtls", &self.mtls)
            .field(
                "rejection_fetcher",
                &self.rejection_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "applied_revision_fetcher",
                &self.applied_revision_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "exporter_health_fetcher",
                &self.exporter_health_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "config_hash_fetcher",
                &self.config_hash_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "partial_compat_fetcher",
                &self.partial_compat_fetcher.as_ref().map(|_| "<fn>"),
            )
            .finish()
    }
}

impl HeartbeatConfig {
    /// Clamp the server-suggested interval into a safe band. Defence
    /// against a buggy CP config that returns 0 or a week.
    pub fn sanitised(url: String, dp_id: String, interval: Duration, mtls: MtlsBundle) -> Self {
        const MIN: Duration = Duration::from_secs(5);
        const MAX: Duration = Duration::from_secs(300);
        let interval = interval.clamp(MIN, MAX);
        Self {
            url,
            dp_id,
            // Minted here because this is the single constructor and
            // main builds the config exactly once per boot — the id
            // lives as long as the process (#592).
            instance_id: uuid::Uuid::new_v4().to_string(),
            hostname: hostname::get()
                .map(|h| h.to_string_lossy().into_owned())
                .unwrap_or_default(),
            interval,
            mtls,
            rejection_fetcher: None,
            applied_revision_fetcher: None,
            exporter_health_fetcher: None,
            config_hash_fetcher: None,
            partial_compat_fetcher: None,
        }
    }

    /// Wire a supervisor's rejection callback. The closure is cloned
    /// per-heartbeat call (cheap — it's an Arc).
    pub fn with_rejection_fetcher(mut self, fetcher: RejectionFetcher) -> Self {
        self.rejection_fetcher = Some(fetcher);
        self
    }

    /// Wire the supervisor's applied-revision source (#519 B.3).
    pub fn with_applied_revision_fetcher(mut self, fetcher: AppliedRevisionFetcher) -> Self {
        self.applied_revision_fetcher = Some(fetcher);
        self
    }

    /// Wire the exporter delivery-counter source (#519 D.2).
    pub fn with_exporter_health_fetcher(mut self, fetcher: ExporterHealthFetcher) -> Self {
        self.exporter_health_fetcher = Some(fetcher);
        self
    }

    /// Wire the supervisor's applied config-hash source (#774).
    pub fn with_config_hash_fetcher(mut self, fetcher: ConfigHashFetcher) -> Self {
        self.config_hash_fetcher = Some(fetcher);
        self
    }

    /// Wire the supervisor's partially-compatible aggregate source (#871).
    pub fn with_partial_compat_fetcher(mut self, fetcher: PartialCompatFetcher) -> Self {
        self.partial_compat_fetcher = Some(fetcher);
        self
    }
}

/// Spawn the heartbeat worker. Returns the JoinHandle so `main` can
/// await it at shutdown. Errors during individual heartbeats are
/// logged, not propagated — a heartbeat that can't reach the CP is
/// noisy, not fatal.
pub fn spawn(
    cfg: HeartbeatConfig,
    mut cancel: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        run(cfg, &mut cancel).await;
    })
}

async fn run(cfg: HeartbeatConfig, cancel: &mut watch::Receiver<bool>) {
    let client = match build_client(&cfg.mtls) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            tracing::error!(error = %e, "heartbeat: build mTLS reqwest client failed; disabled");
            return;
        }
    };
    let started = Instant::now();
    let mut ticker = tokio::time::interval(cfg.interval);
    // Skip the catch-up fire — we want the first beat to happen
    // immediately at spawn but subsequent ones to follow the tick
    // schedule without bursting if we fall behind.
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    tracing::info!(
        url = %cfg.url,
        dp_id = %cfg.dp_id,
        instance_id = %cfg.instance_id,
        hostname = %cfg.hostname,
        interval_secs = cfg.interval.as_secs(),
        "heartbeat started (mTLS)",
    );

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let uptime = started.elapsed().as_secs() as i64;
                match send(&client, &cfg, uptime).await {
                    Ok(()) => tracing::debug!("heartbeat ok"),
                    Err(e) => tracing::warn!(error = %e, "heartbeat failed"),
                }
            }
            _ = cancel.changed() => {
                if *cancel.borrow() {
                    tracing::info!("heartbeat shutting down");
                    return;
                }
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct HeartbeatBody<'a> {
    dp_id: &'a str,
    /// Per-boot runtime identity (#592). cp-api keys instance rows on
    /// `(dp_id, instance_id)` so N replicas sharing one cert show up
    /// as N instances instead of one last-writer-wins row.
    instance_id: &'a str,
    /// OS hostname for display (pod name on k8s).
    hostname: &'a str,
    uptime_seconds: i64,
    version: &'a str,
    /// Guardrail `kind` discriminators this node can serve (#519 B.6).
    /// Always present so cp-api can hide / flag kinds the DP can't
    /// serve. Fixed at compile time — a build without the `bedrock`
    /// feature does not advertise `bedrock`.
    supported_guardrail_kinds: &'static [&'static str],
    /// Highest etcd/kine revision the watch supervisor has applied
    /// (#519 B.3). `0` = snapshot not loaded yet. cp-api compares this
    /// against the revision returned by its own kine writes: a DP with
    /// `applied_revision >= write_revision` has seen that write.
    applied_revision: i64,
    /// The sha256 the DP computed over its applied (served) config set
    /// (#774). Omitted from the wire when the supervisor has not applied a
    /// snapshot yet, or the fetcher isn't wired (tests / managed-mode
    /// configs), so cp-api still sees the historical body shape — cp-api
    /// records it on telemetry-bearing beats and tolerates its absence.
    /// Present, it lets cp-api diff the hash a node applied against the
    /// hash it expects that node to serve.
    #[serde(skip_serializing_if = "Option::is_none")]
    config_hash: Option<String>,
    /// Per-exporter delivery counters (#519 D.2), sorted by exporter
    /// name. Always present; empty when no exporter pipeline has
    /// started. Counters reset when an exporter's pipeline is rebuilt
    /// on config change.
    exporter_health: Vec<ExporterHealthWire>,
    /// Loader rejections the supervisor has accumulated since last
    /// drain. Omitted from the wire when empty so legacy / managed-mode
    /// CP endpoints (which don't yet parse this field) still see the
    /// historical body shape. See issue #115.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    rejected_resources: Vec<RejectedResourceWire>,
    /// Resources served with unknown fields ignored, aggregated per
    /// (kind, field) with row counts (#871). Omitted when empty for the
    /// same historical-shape tolerance as `rejected_resources`; cp-api's
    /// heartbeat handler accepts unknown fields, so an older CP simply
    /// ignores this until AIBP-Cloud#1227 surfaces it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    partially_compatible_resources: Vec<PartialCompatWire>,
}

/// Cap on the `last_error` excerpt forwarded per exporter. The pipeline
/// already trims sink errors to 200 chars; this is the wire-side
/// guarantee so a future verbose sink can't bloat the heartbeat.
const EXPORTER_LAST_ERROR_MAX_CHARS: usize = 256;

/// Defensive cap on the reported `config_hash` length. The applied hash
/// is a 64-char sha256 hex string, so this never triggers in practice —
/// it matches the cp-api ingestion contract (`config_hash` ≤ 128 chars)
/// so a future hash-scheme change can't overflow the CP's column.
const CONFIG_HASH_MAX_CHARS: usize = 128;

/// On-the-wire shape of one exporter's delivery health (#519 D.2). Kept
/// separate from `aibp_obs::SinkStatsSnapshot` so the obs crate's
/// internal counters can evolve without forcing a wire bump.
#[derive(Debug, Serialize)]
struct ExporterHealthWire {
    name: String,
    delivered_batches: u64,
    failed_batches: u64,
    last_error: Option<String>,
