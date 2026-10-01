//! aibp — single-binary AI gateway entrypoint.
//!
//! Startup sequence (spec §1):
//!  1. Parse CLI args (`--config <path>`)
//!  2. Load + validate config (YAML/TOML/JSON, `AIBP__*` env overrides)
//!  3. Initialise tracing
//!  4. Connect to etcd with 5s × 5 retry
//!  5. Bootstrap initial snapshot
//!  6. Spawn watch supervisor
//!  7. Build proxy router
//!  8. Build admin router + dedicated metrics listener
//!  9. Bind + serve the ports (tokio::select! with shutdown signal)
//! 10. On SIGINT/SIGTERM: cancel supervisor, stop accepting, join

use std::error::Error as StdError;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// jemalloc as the global allocator on the shipped/benched targets
// (Linux glibc): under the thread-per-core saturation load, allocator
// time drops from ~15% of request CPU (glibc malloc) to ~6%. Other
// targets keep the system allocator. One deploy caveat: jemalloc bakes
// the build host's page size into the binary, so an aarch64 binary
// built on a 4K-page host aborts at startup on a 64K-page kernel —
// cross-building for such kernels needs JEMALLOC_SYS_WITH_LG_PAGE=16,
// which runs on both page sizes.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

// Heap profiling is on from the first allocation, so a profile can be taken
// from a gateway that is already misbehaving, and the automatic dump near
// the memory limit has something to write. One allocation in every 2 MiB
// (2^21 bytes) on average is sampled with its stack. jemalloc reads this
// symbol at startup and then `_RJEM_MALLOC_CONF`, which overrides it — an
// operator turns sampling off with `_RJEM_MALLOC_CONF=prof_active:false`.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[export_name = "_rjem_malloc_conf"]
pub static MALLOC_CONF: Option<&'static u8> =
    Some(&b"prof:true,prof_active:true,lg_prof_sample:21\0"[0]);

// jemalloc parks freed pages as "dirty" and only advances their decay clock
// on later allocator activity in the same arena, so after a burst of
// large-payload traffic an idle gateway keeps its peak RSS indefinitely
// (#968: a 60s burst of ~120KiB bodies left +38MB resident, flat, on an
// otherwise idle process). The background purge thread decouples purging
// from traffic. Enabled via runtime mallctl on purpose: the equivalent
// `opt.background_thread` startup path carries an upstream warning that it
// "may cause crash or deadlock during initialization". Failure is never
// fatal — foreground decay still bounds RSS under load; only idle-time
// reclamation is lost, which the warning makes visible.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn enable_jemalloc_background_thread() -> Result<bool, tikv_jemalloc_ctl::Error> {
    use tikv_jemalloc_ctl::background_thread;
    // Write-then-read-back: the write is a request, the read is the fact.
    // The outcome is returned so the unit test exercises this function
    // itself — a broken body must fail the test, not stay silently green.
    let outcome = background_thread::write(true).and_then(|()| background_thread::read());
    match &outcome {
        Ok(true) => tracing::info!("jemalloc background purge thread enabled"),
        Ok(false) => tracing::warn!(
            "jemalloc background purge thread did not enable on this target; \
             freed memory will not return to the OS while the process is idle"
        ),
        Err(e) => tracing::warn!(
            error = %e,
            "failed to enable jemalloc background purge thread; freed memory \
             will not return to the OS while the process is idle"
        ),
    }
    outcome
}

mod cert_bundle;
mod export;
mod heartbeat;
mod managed_bundle;
mod proxy_protocol;
mod telemetry;

use aibp_admin::{AdminState, ConfigStore, EtcdConfigStore, FileManagedStore};
use aibp_cache::{Cache, MemoryCache};
use aibp_core::models::Adapter;
use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{
    AibpSnapshot, CacheBackend, Config, ConfigStatus, EtcdConfig, EtcdTlsConfig, RateLimitBackend,
    SourceKind,
};
use aibp_etcd::{EtcdConfigProvider, SnapshotCache, Supervisor, WatchedPrefix};
use aibp_gateway::{Hub, UpstreamHttpConfig};
use aibp_obs::{init_tracing, Metrics};
use aibp_provider_anthropic::AnthropicBridge;
use aibp_provider_azure_openai::AzureOpenAiBridge;
use aibp_provider_bedrock::BedrockBridge;
use aibp_provider_openai::OpenAiBridge;
use aibp_provider_vertex::VertexBridge;
use aibp_proxy::background::run_background_model_check_once;
use aibp_proxy::{CacheBackends, ProxyState};
use aibp_ratelimit::{Limiter, RedisStore};
use clap::Parser;
use etcd_client::{Certificate, ConnectOptions, Identity, TlsOptions};
use std::time::Duration;
use tokio::sync::watch;

#[derive(Debug, Parser)]
#[command(
    name = "aibp",
    version = aibp_core::BUILD_VERSION.as_str(),
    about = "AIBP gateway",
    subcommand_negates_reqs = true
)]
struct Cli {
    /// Path to the bootstrap config file (YAML / TOML / JSON).
    #[arg(short, long, env = "AIBP_CONFIG", required = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<CliCommand>,
}

#[derive(Debug, clap::Subcommand)]
enum CliCommand {
    /// Validate a resources file (the `resources_file` source) without
    /// booting any listener: the identical read → interpolate → desugar
    /// → validate pipeline runs and the process exits 0 on success or
    /// non-zero with the full aggregated error report. `${VAR}`
    /// references resolve against this process's environment.
    Validate {
        /// Path to the resources file to validate.
        #[arg(long)]
        resources: PathBuf,
    },
    /// Export the resources currently stored in etcd as a `resources.yaml`
    /// the file source (`resources_file`) can load back — the migration /
    /// backup path for a standalone deployment moving from the Admin API
    /// plus etcd to the declarative file. References are resugared to
    /// names, ids are dropped (the file derives them), and live
    /// credentials are replaced with `${VAR}` placeholders unless
    /// `--reveal-secrets` is given.
    Export {
        /// etcd endpoints to read from (comma-separated or repeated).
        #[arg(long, value_delimiter = ',', required = true)]
        etcd: Vec<String>,
        /// Key prefix the resources are stored under. Defaults to the same
        /// canonical prefix the gateway reads from (`etcd.prefix`).
        #[arg(long, default_value_t = EtcdConfig::default().prefix)]
        prefix: String,
        /// Emit real stored credential values inline instead of `${VAR}`
        /// placeholders. UNSAFE — the output then contains live secrets;
        /// intended only for air-gapped, same-host migration.
        #[arg(long)]
        reveal_secrets: bool,
        /// Write the resources file here instead of stdout.
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
}

/// Threads left to the control surfaces when the proxy serves from
/// thread-per-core workers.
///
/// The proxy's own runtimes belong to its workers in that mode, so this
/// runtime is only running the etcd watch, the admin and metrics
/// listeners, signal handling, and the background exporters. Two threads
/// keep a config reload from stalling behind a telemetry flush without
/// taking a core back from the workers.
const CONTROL_RUNTIME_THREADS: usize = 2;

/// How long the exit waits for the log queue to reach its sink.
///
/// Its own constant rather than `shutdown.min_drain_secs`: that knob
/// sizes the CONNECTION drain against a load balancer's detection
/// latency, `0` is a legal and used value for it (the e2e harness sets
/// exactly that), and a zero-length flush would drop the shutdown log
/// every time.
const LOG_FLUSH_DEADLINE: Duration = Duration::from_secs(5);

fn main() -> anyhow::Result<()> {
    // Install the process-level rustls CryptoProvider before anything
    // else touches TLS. rustls 0.23 dropped implicit provider selection
    // and panics at first use when both `aws-lc-rs` and `ring` features
    // are reachable (or neither is) — which is the case here through
    // transitive deps on reqwest + etcd-client + tokio-rustls.
    //
    // We pick aws-lc-rs because it's the upstream default as of
    // rustls 0.23, FIPS-capable, and what every compiled-in crate
    // already depends on transitively. Falls back to ring only if
    // the process somehow has a provider installed already (idempotent).
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

    let cli = Cli::parse();

    // Subcommands run without loading the bootstrap config or booting
    // any listener.
    match cli.command {
        Some(CliCommand::Validate { resources }) => return run_validate(&resources),
        Some(CliCommand::Export {
            etcd,
            prefix,
            reveal_secrets,
            output,
        }) => {
            return tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?
                .block_on(export::run(export::ExportArgs {
                    endpoints: etcd,
                    prefix,
                    reveal_secrets,
                    output,
                }));
        }
        None => {}
    }

    let config_path = cli
        .config
        .expect("clap enforces --config unless a subcommand is given");

    // Steps 1-2: config. Read before the runtime exists because
    // `proxy.thread_per_core` and `proxy.workers` decide how many threads
    // this runtime gets — and, in thread-per-core mode, that it is not
    // the runtime serving proxy traffic at all.
    let cfg = Config::load_from_path(Some(&config_path))
        .map_err(|e| anyhow::anyhow!("config load failed: {e}"))?;

    let mut builder = tokio::runtime::Builder::new_multi_thread();
    builder.enable_all();
    builder.worker_threads(if cfg.proxy.thread_per_core_enabled() {
        CONTROL_RUNTIME_THREADS
    } else {
        cfg.proxy.worker_threads()
    });
    builder.build()?.block_on(async_main(cfg))
}

async fn async_main(cfg: Config) -> anyhow::Result<()> {
    // Step 3: process logging. Trace export is not wired here — it is an
    // `observability_exporters` entry (kind = otlp_http) resolved from the
    // live resource snapshot, not a boot-time pipeline.
    init_tracing(&cfg.observability).map_err(|e| anyhow::anyhow!("tracing init failed: {e}"))?;

    // Keys that name no setting, and setting values that do nothing. Warned
    // about only now, because the subscriber above is what makes a warning
    // visible at all. An ignored key is reported whatever the log level: it
    // is a misspelled setting as often as a retired one, and that is
    // visible nowhere else — so when the level filters WARN out, it goes
    // straight to stderr instead.
    let warn_enabled = tracing::enabled!(tracing::Level::WARN);
    for ignored in cfg.ignored_keys() {
        if warn_enabled {
            tracing::warn!("{ignored}");
        } else {
            eprintln!("WARN {ignored}");
        }
    }
    for retired in cfg.observability.retired_settings() {
        tracing::warn!("{retired}");
    }

    // `AIBP_*` variables that name no setting. Same reason for the
    // placement: the load that dropped them ran before the subscriber.
    for ignored in Config::ignored_env_overrides() {
        tracing::warn!("{ignored}");
    }

    // After tracing so the enable outcome is observable in the logs; the
    // returned outcome is already logged inside.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let _ = enable_jemalloc_background_thread();
    aibp_obs::memory::register_runtime("control", tokio::runtime::Handle::current());

    // Everything from here on is inside the drained scope, because
    // everything from here on can log and then fail: `?` would otherwise
    // return with those lines still queued for a writer thread nobody is
    // going to flush, and a boot that fails is precisely when the log is
    // the only thing an operator has. The flush result is discarded on
    // purpose — see `shutdown_logging`, there is nowhere left to report a
    // sink that is not taking bytes.
    let outcome = async {
        // Before any bridge builds its `reqwest::Client` — the connection
        // pools are constructed once and can't be reconfigured afterwards.
        aibp_gateway::upstream_http::init(upstream_http_config(&cfg.upstream)?)
            .map_err(|e| anyhow::anyhow!("upstream TLS init failed: {e}"))?;
        aibp_gateway::ssrf::init(&cfg.outbound.ssrf_protection)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        aibp_gateway::media_fetch::init(
            &cfg.upstream.media_fetch,
            cfg.proxy.request_body_limit_bytes,
        );
        aibp_provider_bedrock::init_mantle_endpoint(cfg.upstream.bedrock.mantle_endpoint.clone());
        run(cfg).await
    }
    .await;
    let _ = aibp_obs::shutdown_logging(LOG_FLUSH_DEADLINE);
    outcome
}

/// `aibp validate --resources <file>`: run the identical file-source
/// pipeline (read → interpolate → desugar → canonical schema validation
/// → typed decode → cross-reference checks) that boot and SIGHUP reload
/// use, without booting any listener, then check that every enabled
/// guardrail row actually builds. Exit 0 on success; on failure the
/// aggregated error report (every problem, with kind / entry / field
/// context) goes to stderr and the process exits non-zero.
fn run_validate(resources: &Path) -> anyhow::Result<()> {
    let snapshot = match aibp_core::filesource::load_resources_file(resources, 1) {
        Ok(snapshot) => snapshot,
        Err(report) => {
            eprintln!("{report}");
            std::process::exit(1);
        }
    };
    // Loading only proves the file parses. A guardrail row whose config
    // does not build — an invalid regex, an unknown detector, a
    // `kind: custom` script with a syntax error — is dropped from the
    // chain while the gateway keeps serving. Runtime status reports that
    // rejection, but this command still needs to fail synchronously rather
    // than validate a file whose screening rule cannot run.
    let unbuildable = aibp_guardrails::unbuildable_guardrail_rows(&snapshot.guardrails, None);
    if !unbuildable.is_empty() {
        eprintln!(
            "resources file {}: {} guardrail(s) load but cannot run:",
            resources.display(),
            unbuildable.len(),
        );
        for row in &unbuildable {
            eprintln!("  - guardrails ({:?}): {}", row.name, row.reason);
        }
        std::process::exit(1);
    }
    // An enabled guardrail nothing attaches is inert — a scope target can be
    // deleted, so this is legitimate rather than malformed, and the exit code
    // stays 0. But `validate` is the one place an operator looks BEFORE
    // deploying, and the runtime WARN they would otherwise have to notice in
    // a log is the only other signal: the row loads, the resource count
    // includes it, and no request ever mentions it.
    let unattached = aibp_guardrails::unattached_guardrail_names(
        &snapshot.guardrails,
        &snapshot.guardrail_attachments,
    );
    if !unattached.is_empty() {
        eprintln!(
            "resources file {}: {} enabled guardrail(s) have no attachment and inspect no traffic:",
            resources.display(),
            unattached.len(),
        );
        for name in &unattached {
            eprintln!(
                "  - guardrails ({name:?}): add a guardrail_attachments entry to put it in force"
            );
        }
    }
    // Operations whose ids collide after tool-name sanitization load and
    // stay callable under a `_2` / `_3` … suffix, so this is not an error —
    // but the suffixed names are not the ones the spec's author wrote.
    for (name, duplicates) in openapi_tool_name_collisions(&snapshot.mcp_servers) {
        eprintln!(
            "resources file {}: warning: mcp_servers ({name:?}): operations share a tool name \
             after sanitization and are served with a _2, _3 … suffix: {}",
            resources.display(),
            duplicates.join(", "),
        );
    }
    println!(
        "OK: {} loaded {} resource(s)",
        resources.display(),
        snapshot.total_entries(),
    );
    Ok(())
}

/// `(server name, colliding base tool names)` for each `type: openapi`
/// server whose operations collide after tool-name sanitization.
fn openapi_tool_name_collisions(
    servers: &aibp_core::ResourceTable<aibp_core::McpServer>,
) -> Vec<(String, Vec<String>)> {
    let mut out: Vec<(String, Vec<String>)> = servers
        .entries()
        .into_iter()
        .filter(|e| e.value.server_type == aibp_core::McpServerType::Openapi)
        .filter_map(|e| {
            let spec = e.value.spec.as_ref()?;
            let duplicates = aibp_core::mcp_openapi::generate(spec).ok()?.duplicates;
            (!duplicates.is_empty()).then(|| (e.value.name.clone(), duplicates))
        })
        .collect();
    out.sort();
    out
}

/// Is this gauge label set still describing something the configuration
/// contains?
///
/// The retirement sweep asks this per series: `Gone` when the api key no
/// longer exists, `Stale` when it exists but the series no longer matches
/// it (see `Metrics::retire_stale_gauges`). Two rules keep
/// it from retiring live data:
///
/// Absence has to be POSITIVE: only a label this can resolve, and whose
/// resource is genuinely gone, counts as dead. Anything undecidable stays
/// live, because a wrongly retired gauge hides real state — a worse outcome
/// than the stale sample retirement exists to clean up.
///
/// Both families are therefore judged on `api_key_id` alone, which is the
/// one label here that is an id the snapshot can be asked about:
///
/// - The budget family additionally compares the whole member triple and
///   every selected name label. A bare existence check would call BOTH
///   label sets live after a rebind or a rename and leave the pre-change
///   sample frozen under the same `api_key_id`, which is the case it exists
///   to catch. The values are resolved from the api-key row and the team /
///   member documents exactly as the emitter resolves them
///   (`aibp_core::KeyOwnerNames`), so the comparison is exact. The
///   rate-limit family compares its selected `api_key_name` the same way.
/// - The rate-limit family's `model` is checked because the emit site
///   collapses it to the configured set first (`usage_attr::
///   metric_model_label`): an exact model name, a wildcard ROW name like
///   `openai/*`, or the `unresolved` placeholder. All three are decidable
///   — the first two resolve by name, the third is a placeholder. Were the
///   raw caller string still reaching the label, this check would retire
///   live series every sweep, because a wildcard alias serves concrete
///   names that are in no `models` row.
fn gauge_series_is_live(
    snap: &AibpSnapshot,
    series: aibp_obs::LiveGaugeSeries<'_>,
) -> aibp_obs::GaugeLiveness {
    use aibp_obs::GaugeLiveness::{Gone, Live, Stale};
    let judge = |matches: bool| if matches { Live } else { Stale };
    const UNKNOWN: &str = "unknown";
    // What `metric_model_label` emits when nothing resolved. It names no
    // row, so it is a placeholder like `unknown` and must never be retired.
    // Taken from the emitter's own constant rather than spelled again here:
    // the two drifting apart would silently start retiring live series.
    const UNRESOLVED: &str = aibp_proxy::UNRESOLVED_MODEL_LABEL;
    // A name label the series' selection does not keep is `None` and is
    // not judged: that series does not carry it.
    let name_matches = |label: Option<&str>, current: Option<&str>| {
        label.is_none_or(|label| current.unwrap_or(UNKNOWN) == label)
    };
    match series {
        aibp_obs::LiveGaugeSeries::Budget {
            api_key_id,
            team_id,
            user_id,
            user_name,
            api_key_name,
            team_name,
        } => {
            let Some(entry) = snap.apikeys.get_by_id(api_key_id) else {
                return Gone;
            };
            let key = &entry.value;
            // The resolution the emitter uses (`quota::budget_labels`).
            let owner = aibp_core::KeyOwnerNames::resolve(snap, key);
            judge(
                key.team_id.as_deref().unwrap_or(UNKNOWN) == team_id
                    && key.user_id.as_deref().unwrap_or(UNKNOWN) == user_id
                    && owner.user_name(key).unwrap_or(UNKNOWN) == user_name
                    && name_matches(api_key_name, key.telemetry_name())
                    && name_matches(team_name, owner.team_name()),
            )
        }
        aibp_obs::LiveGaugeSeries::RatelimitRemaining {
            api_key_id,
            model,
            api_key_name,
        } => {
            let Some(entry) = snap.apikeys.get_by_id(api_key_id) else {
                return Gone;
            };
            judge(
                name_matches(api_key_name, entry.value.telemetry_name())
                    && (model == UNKNOWN
                        || model == UNRESOLVED
                        || snap.models.get_by_name(model).is_some()),
            )
        }
    }
}

/// SIGHUP → re-run the whole file-source pipeline against the same
/// resources file. Success swaps the snapshot atomically (the same
/// [`SnapshotHandle::store`] the etcd watch supervisor uses), stamping
/// entries with the next generation as their revision; failure keeps
/// serving the previous snapshot and logs the aggregated error report
/// at WARN. There is deliberately no file watcher — reloads are
/// explicit.
async fn file_reload_loop(
    path: PathBuf,
    handle: SnapshotHandle<AibpSnapshot>,
    config_status: ConfigStatus,
    mut cancel: watch::Receiver<bool>,
) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut hup = match signal(SignalKind::hangup()) {
            Ok(s) => s,
            Err(e) => {
                tracing::error!(error = %e, "cannot install SIGHUP handler; resources file reload disabled");
                return;
            }
        };
        // The boot load stamped revision 1; each successful reload
        // bumps the generation so snapshot consumers observe a change.
        let mut generation: i64 = 1;
        loop {
            tokio::select! {
                _ = hup.recv() => {
                    // File IO + the full parse/validate pipeline are
                    // synchronous — run them off the async workers so a
                    // large file can't stall in-flight requests.
                    let load_path = path.clone();
                    let next_generation = generation + 1;
                    let reload_status = config_status.clone();
                    let loaded = tokio::task::spawn_blocking(move || {
                        aibp_core::filesource::load_resources_file_tracked(
                            &load_path,
                            next_generation,
                            true,
                            &reload_status,
                        )
                    })
                    .await;
                    let loaded = match loaded {
                        Ok(result) => result,
                        Err(join_err) => {
                            tracing::warn!(
                                file = %path.display(),
                                error = %join_err,
                                "resources file reload task failed — keeping the previous snapshot",
                            );
                            continue;
                        }
                    };
                    match loaded {
                        Ok(snapshot) => {
                            generation += 1;
                            let resources = snapshot.total_entries();
                            handle.store(snapshot);
                            tracing::info!(
                                file = %path.display(),
                                resources,
                                generation,
                                "resources file reloaded",
                            );
                        }
                        Err(report) => {
                            tracing::warn!(
                                file = %path.display(),
                                "resources file reload failed — keeping the previous snapshot:\n{report}",
                            );
                        }
                    }
                }
                changed = cancel.changed() => {
                    if changed.is_err() || *cancel.borrow() {
                        break;
                    }
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        // No SIGHUP on this platform: the boot-time load stays in
        // effect until restart.
        let _ = (path, handle);
        loop {
            if cancel.changed().await.is_err() || *cancel.borrow() {
                break;
            }
        }
    }
}

/// Which managed-mode mTLS bootstrap path to take, given whether a
/// bundle is persisted on disk and whether the env/file vars supply a
/// fresh one. Pure so the precedence rule is unit-tested independently
/// of the side-effecting boot.
#[derive(Debug, PartialEq, Eq)]
enum ManagedBootPath {
    /// Neither a persisted bundle nor supplied certs — cannot boot.
    MissingBundle,
    /// Supplied certs take precedence: (re)provision from them,
    /// overwriting any persisted bundle. This is what makes a CA
    /// rotation land — the on-disk bundle may be stale (#265).
    ProvisionFromEnv,
    /// No supplied certs; reuse the bundle persisted by a prior boot.
    ReusePersisted,
}

/// Supplied certs win over the persisted bundle. Before #265 a persisted
/// bundle was preferred even when env vars carried freshly-rotated
/// certs, so a rotated CP CA left the DP pinned to a stale CA and every
/// etcd/heartbeat connection failed with `UnknownIssuer`.
fn select_managed_boot_path(bundle_on_disk: bool, bundle_provided: bool) -> ManagedBootPath {
    if bundle_provided {
        ManagedBootPath::ProvisionFromEnv
    } else if bundle_on_disk {
        ManagedBootPath::ReusePersisted
    } else {
        ManagedBootPath::MissingBundle
    }
}

/// Run `job` every `period` until cancelled. Two callers: the metrics
/// upkeep sweep and the inert-guardrail sweep.
async fn run_periodic<F, Fut>(mut cancel: watch::Receiver<bool>, period: Duration, job: F)
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let mut interval = tokio::time::interval(period);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        if *cancel.borrow() {
            break;
        }
        tokio::select! {
            _ = interval.tick() => job().await,
            changed = cancel.changed() => {
                if changed.is_err() || *cancel.borrow() {
                    break;
                }
            }
        }
    }
}

/// Factored out of `main` so the integration tests can drive the full
/// startup with a real config struct and still use `#[tokio::test]`.
async fn run(mut cfg: Config) -> anyhow::Result<()> {
    // Applied to every listener. `0` (the default) keeps idle client
    // connections open until the peer closes them.
    let downstream_idle_timeout = (cfg.downstream.idle_timeout_secs > 0)
        .then(|| Duration::from_secs(cfg.downstream.idle_timeout_secs));
    // Here rather than in `main` so anything that drives `run` directly —
    // the integration tests — gets the configured interval instead of
    // silently falling back to the default.
    aibp_proxy::sse_keepalive::init(
        (cfg.downstream.sse_keepalive_interval_secs > 0)
            .then(|| Duration::from_secs(cfg.downstream.sse_keepalive_interval_secs)),
    );

    // Operator-supplied extra trust root, threaded into every
    // outbound mTLS client (etcd, heartbeat, telemetry).
    // Needed for e2e / on-prem deployments where the
    // CP serves a cert distinct from the cert-manager-issued client-
    // cert CA. Production with public-CA certs leaves this `None`.
    let extra_ca_pem =
        managed_bundle::read_optional_ca_pem(cfg.managed.cp_ca_cert_file.as_deref())?;

    // Managed-mode bootstrap. First boot materialises the dashboard-
    // issued cert bundle. Subsequent boots re-use the persisted files
    // and synthesise heartbeat config from config + dp_id_file.
    let heartbeat_cfg: Option<heartbeat::HeartbeatConfig> = if cfg.managed.is_managed() {
        let bundle_on_disk = managed_bundle::bundle_exists(&cfg.managed.mtls_dir);
        let bundle_provided = cfg.managed.cert_bundle_provided();
        // Log the branch inputs so operators don't have to guess why
        // their DP could not bootstrap.
        tracing::info!(
            bundle_exists = bundle_on_disk,
            cert_bundle_provided = bundle_provided,
            mtls_dir = %cfg.managed.mtls_dir,
            "managed-mode bootstrap branch inputs",
        );
        let boot_path = select_managed_boot_path(bundle_on_disk, bundle_provided);
        if boot_path == ManagedBootPath::MissingBundle {
            // In managed mode we MUST have at least one of:
            //   - a persisted bundle in mtls_dir (subsequent boot)
            //   - cert + key + CA PEMs (api7ee parity, dashboard mint)
            // Silently proceeding with the placeholder etcd endpoint
            // from config.managed.yaml turns into an opaque gRPC "dns
            // error" minutes later — instead, fail the boot loudly
            // with exactly what's missing.
            anyhow::bail!(
                "managed mode is enabled but no boot path is available: \
                 cert_bundle_provided={}; \
                 set AIBP_MANAGED__CP_CERT_PEM + _KEY_PEM + _CA_PEM \
                 (or AIBP_MANAGED__CP_CERT_FILE + _KEY_FILE + _CA_FILE), \
                 or persist an mTLS bundle at {:?}",
                bundle_provided,
                cfg.managed.mtls_dir,
            );
        }
        if boot_path == ManagedBootPath::ProvisionFromEnv {
            // Supplied certs win over any persisted bundle: materialise
            // them to `mtls_dir` (overwriting a stale bundle — the #265
            // CA-rotation fix), parse env_id + dp_id from the leaf SAN,
            // and populate cfg.etcd.*. No /dp/register round-trip.
            tracing::info!("managed mode: provisioning from supplied cert bundle (api7ee parity)");
            let p = cert_bundle::provision(&cfg.managed)
                .await
                .map_err(|e| anyhow::anyhow!("DP cert-bundle provisioning failed: {e:#}"))?;
            let etcd_url = derive_cp_etcd_url(&cfg.managed)?;
            tracing::info!(
                dp_id = %p.dp_id,
                env_id = %p.env_id,
                etcd = %etcd_url,
                "provisioned with dashboard-issued cert bundle",
            );
            cfg.etcd.endpoints = vec![etcd_url];
            cfg.etcd.env_id = p.env_id.clone();
            cfg.etcd.tls = Some(EtcdTlsConfig {
                ca_cert_file: p.ca_cert_path.to_string_lossy().into_owned(),
                client_cert_file: p.client_cert_path.to_string_lossy().into_owned(),
                client_key_file: p.client_key_path.to_string_lossy().into_owned(),
                domain_name: None,
            });
            // Persist dp_id + env_id so subsequent boots take the
            // bundle-on-disk path without re-running provisioning.
            managed_bundle::persist_dp_id_for_provisioning(&cfg.managed, &p.dp_id, &p.env_id)
                .await
                .map_err(|e| anyhow::anyhow!("persist dp_id/env_id sidecars: {e:#}"))?;
            // Heartbeat — same shape as register branch. The
            // heartbeat path under cp_base_url is fixed
            // (`/dp/heartbeat`); we don't need a server response to
            // know it.
            let cp_base = cfg
                .managed
                .cp_base_url
                .as_deref()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "managed.cp_base_url required for heartbeat when cert bundle is provided"
                    )
                })?;
            Some(heartbeat::HeartbeatConfig::sanitised(
                heartbeat::heartbeat_url(cp_base),
                p.dp_id,
                std::time::Duration::from_secs(cfg.managed.heartbeat_interval_secs),
                heartbeat::MtlsBundle {
                    ca_cert_path: p.ca_cert_path,
                    client_cert_path: p.client_cert_path,
                    client_key_path: p.client_key_path,
                    extra_ca_pem: extra_ca_pem.clone(),
                },
            ))
        } else if boot_path == ManagedBootPath::ReusePersisted {
            // Bundle persisted from a previous boot; load the dp_id
            // and env_id from disk and synthesise heartbeat config
            // from the configured cp_base_url. Registration doesn't
            // re-run — but we still have to carry over the etcd
            // endpoint, bundle paths and env_id, otherwise the etcd
            // client uses the placeholder from config.managed.yaml
            // and reads/writes against the wrong (empty) tenant
            // prefix.
            tracing::info!("managed mode: reusing persisted mTLS bundle");
            // Derive the real etcd endpoint from cp_base_url /
            // cp_etcd_endpoint — same logic as the cert-bundle
            // provision path. Without this the placeholder
            // "https://placeholder-overridden-at-register:2379"
            // from config.managed.yaml survives into the etcd dial,
            // causing the stale-endpoint bug (AIBP-Cloud#289).
            let etcd_url = derive_cp_etcd_url(&cfg.managed)?;
            tracing::info!(etcd = %etcd_url, "managed mode: etcd endpoint for subsequent boot");
            cfg.etcd.endpoints = vec![etcd_url];
            cfg.etcd.tls = Some(EtcdTlsConfig {
                ca_cert_file: managed_bundle::ca_cert_path(&cfg.managed.mtls_dir)
                    .to_string_lossy()
                    .into_owned(),
                client_cert_file: managed_bundle::client_cert_path(&cfg.managed.mtls_dir)
                    .to_string_lossy()
                    .into_owned(),
                client_key_file: managed_bundle::client_key_path(&cfg.managed.mtls_dir)
                    .to_string_lossy()
                    .into_owned(),
                domain_name: None,
            });
            // Restore env_id from the sibling file written at provision
            // time so `etcd.effective_prefix()` keeps scoping reads to
            // `/aibp/<env_id>/` across DP restarts. Missing file is a
            // hard error — proceeding without env_id would silently
            // pull the wrong (empty-prefix) tenant.
            cfg.etcd.env_id = managed_bundle::read_env_id(&cfg.managed.mtls_dir).map_err(|e| {
                anyhow::anyhow!(
                    "managed mode: bundle on disk but env_id file unreadable at {:?}: {e}",
                    managed_bundle::env_id_path(&cfg.managed.mtls_dir),
                )
            })?;
            match load_heartbeat_config_from_disk(&cfg.managed, extra_ca_pem.clone()) {
                Ok(h) => Some(h),
                Err(e) => {
                    tracing::warn!(error = %e,
                        "managed mode: heartbeat worker disabled (dp_id unreadable)");
                    None
                }
            }
        } else {
            // The branch above caught the "neither supplied bundle nor
            // persisted bundle" case and bailed. This arm is
            // unreachable in managed mode; kept for exhaustiveness.
            unreachable!("managed-mode branch check is exhaustive")
        }
    } else {
        None
    };

    let (cancel_tx, cancel_rx) = watch::channel(false);
    // Flipped when the drain STARTS, where `cancel` is flipped when it
    // ends. Only a listener reads it, and only to hand an HTTP/2
    // downstream its GOAWAY without closing the listener under traffic
    // a balancer is still routing here (AIBP-Cloud#1395).
    let (retire_tx, retire_rx) = watch::channel(false);
    let shutdown = ShutdownWatch {
        retire: retire_rx.clone(),
        cancel: cancel_rx.clone(),
    };

    // Steps 4-6: the resource source — either the standalone resources
    // file (`resources_file` in config) or etcd + watch supervisor.
    // Config validation already guaranteed exactly one is selected.
    let file_source_path = cfg.resources_file.clone().map(PathBuf::from);
    // The supervisor is built before `Metrics` is — and an apply reports
    // its cost by calling into `Metrics`, which owns the recorder. The
    // slot closes that gap: applies before the registry exists (the boot
    // load) report into nothing, every later one lands.
    let metrics_slot: Arc<std::sync::OnceLock<Arc<Metrics>>> = Arc::new(std::sync::OnceLock::new());
    let (snapshot_handle, supervisor, watch_task, admin_client, config_status) =
        if let Some(path) = &file_source_path {
            // FILE MODE: load once at boot, fail fast with the aggregated
            // error report on any problem. SIGHUP re-runs the identical
            // pipeline; a failed reload keeps the last-good snapshot.
            let config_status = ConfigStatus::new(SourceKind::File);
            let snapshot =
                aibp_core::filesource::load_resources_file_tracked(path, 1, true, &config_status)
                    .map_err(|report| anyhow::anyhow!("{report}"))?;
            tracing::info!(
                file = %path.display(),
                resources = snapshot.total_entries(),
                "resources loaded from file",
            );
            let handle = SnapshotHandle::new(snapshot);
            let reload_task = tokio::spawn(file_reload_loop(
                path.clone(),
                handle.clone(),
                config_status.clone(),
                cancel_rx.clone(),
            ));
            (handle, None, reload_task, None, config_status)
        } else {
            // ETCD MODE (unchanged behavior).
            //
            // Before handing endpoints to tonic, probe each one via the
            // stdlib resolver. tonic's HTTP connector collapses any DNS
            // failure into an opaque "dns error" Status (see
            // hyper-util/src/client/legacy/connect/http.rs) — even after the
            // cause-chain logging in aibp-etcd, the deepest cause we see is
            // still whatever getaddrinfo returned. The probe either logs the
            // resolved addresses (DNS works; the failure is higher in the
            // tonic / TLS stack) or logs the raw io::Error (DNS actually
            // fails). Both outcomes narrow triage substantially.
            probe_etcd_dns(&cfg.etcd.endpoints).await;

            // Same extra trust root reused by the etcd connect options.
            let connect_options =
                build_etcd_connect_options_with_extra_ca(&cfg.etcd, extra_ca_pem.as_deref())?;
            // effective_prefix() is `<prefix>/<env_id>` in v3 managed mode
            // (env_id populated from the register response above), bare
            // `<prefix>` in self-hosted dev where env_id is empty.
            let etcd_prefix = cfg.etcd.effective_prefix();
            // The shared pricing catalog, watched alongside the
            // environment's own prefix and folded into the same snapshot.
            // A control plane that does not grant read access to it is
            // tolerated: the supervisor serves without prices rather than
            // without configuration.
            let global_prefix = cfg.etcd.global_prefix();
            // Only a refusal ends the boot here: an etcd that cannot be
            // reached leaves the connection pending and the supervisor
            // dials it again, so the gateway waits for its source instead
            // of exiting on it. See `EtcdConfigProvider::connect`.
            let provider = Arc::new(
                EtcdConfigProvider::connect(
                    &cfg.etcd.endpoints,
                    etcd_prefix.clone(),
                    connect_options.clone(),
                    cfg.etcd.request_timeout(),
                    cfg.etcd.dial_budget(),
                )
                .await
                .map_err(|e| anyhow::anyhow!("etcd connect failed: {e}"))?,
            );
            // Its own connection, for the same reason the admin surface
            // has one: the catalog's range read and watch never queue
            // behind the environment's, and a refusal on one channel does
            // not disturb the other.
            let global_provider = Arc::new(
                EtcdConfigProvider::connect(
                    &cfg.etcd.endpoints,
                    global_prefix.clone(),
                    connect_options.clone(),
                    cfg.etcd.request_timeout(),
                    cfg.etcd.dial_budget(),
                )
                .await
                .map_err(|e| anyhow::anyhow!("etcd connect failed: {e}"))?,
            );
            // Separate connection for the admin read surface — only needed
            // when the admin listener is bound. It could share the config
            // provider's, but keeping two means an admin read and the watch
            // stream never queue behind the same connect, and neither can
            // stall the other's channel.
            // Skipped whenever the admin listener is not bound — managed mode,
            // or `admin.enabled = false` — so admin-off doesn't pay for (or
            // fail boot on) a connection it immediately drops; `/status/models`
            // then reads through the snapshot, as it does in managed mode.
            let admin_client = if cfg.managed.is_managed() || !cfg.admin.enabled {
                None
            } else {
                Some((
                    Arc::new(aibp_etcd::LazyEtcdClient::new(
                        cfg.etcd.endpoints.clone(),
                        connect_options.clone(),
                        cfg.etcd.dial_budget(),
                    )),
                    etcd_prefix.clone(),
                    cfg.etcd.request_timeout(),
                ))
            };
            // Disk recovery is opt-in in both managed and self-hosted modes.
            let snapshot_cache = match cfg.managed.effective_snapshot_cache_path() {
                Some(path) => SnapshotCache::new(path),
                None => SnapshotCache::disabled(),
            };
            let observed = Arc::clone(&metrics_slot);
            let supervisor = Arc::new(
                Supervisor::with_sources(
                    vec![
                        (WatchedPrefix::environment(etcd_prefix), provider),
                        (WatchedPrefix::global(global_prefix), global_provider),
                    ],
                    snapshot_cache,
                )
                .with_apply_observer(Arc::new(move |trigger, events, elapsed| {
                    if let Some(metrics) = observed.get() {
                        metrics.record_config_apply(trigger, events, elapsed);
                    }
                })),
            );
            // Seed the snapshot from disk before the etcd cycle starts so the
            // proxy is ready to serve from cached config the moment the watch
            // task takes its first iteration.
            supervisor.restore_from_cache();
            let config_status = supervisor.config_status();
            let handle = supervisor.handle();
            let watch_task = tokio::spawn(supervisor.clone().run(cancel_rx.clone()));
            (
                handle,
                Some(supervisor),
                watch_task,
                admin_client,
                config_status,
            )
        };
    // Spawn heartbeat worker if we have a config for it. The
    // JoinHandle is awaited after graceful shutdown below so the
    // final in-flight beat drains cleanly.
    //
    // Telemetry shares the heartbeat config: same on-disk mTLS bundle
    // + same cp_base URL host. We derive the
    // /dp/telemetry URL from the /dp/heartbeat URL by swapping the
    // path suffix so the two stay in lock-step on cp_base changes.
    let telemetry_cfg = heartbeat_cfg
        .as_ref()
        .map(|h| telemetry::TelemetryConfig::new(telemetry_url(&h.url), h.mtls.clone()));
    // Steps 7-8: build Hub, shared components, then routers.
    let hub = Arc::new(build_hub());
    // env_id is resolved by now (managed provisioning / sidecar restore
    // above); it becomes the constant `env_id` label on the SLO latency
    // histograms. Standalone DPs leave it empty → "unknown".
    // AIBP-Cloud#1226: operator bucket overrides. Validation errors are
    // boot-fatal — a silently ignored override would leave the deployment
    // reading quantiles off bucket edges it did not choose.
    let histogram_buckets =
        aibp_obs::HistogramBuckets::from_config(&cfg.observability.metrics.buckets)
            .map_err(|e| anyhow::anyhow!(e))?;
    let metrics = Arc::new(
        Metrics::new_with_labels(
            &cfg.etcd.env_id,
            &histogram_buckets,
            &cfg.observability.metrics.labels,
        )
        .map_err(|e| anyhow::anyhow!(e))?,
    );
    let _ = metrics_slot.set(metrics.clone());
    // Spawned here rather than beside the heartbeat worker above because it
    // needs `Metrics`: a usage batch it gives up on is counted against
    // `aibp_usage_event_drops_total`, the same counter the queue's own
    // drops land on.
    //
    // It stops on its own signal rather than `cancel`, flipped once the
    // proxy has finished serving: see `telemetry::stop_after`.
    let (usage_stop_tx, usage_stop_rx) = watch::channel(false);
    let (usage_sink, telemetry_task) = match telemetry_cfg {
        Some(cfg) => {
            let (sink, handle) = telemetry::spawn(cfg, (*metrics).clone(), usage_stop_rx);
            (sink, Some(handle))
        }
        None => (aibp_obs::UsageSink::disabled(), None),
    };
    // Built before the stores below because each Redis-backed store takes
    // the handle: their failures are fail-open by design, so the counter
    // is the only place the degradation shows (#1060).
    // Rate-limit backend (#798). Default `memory` keeps per-process
    // counters; `redis` shares them across every replica so a cluster
    // enforces one global window instead of one-per-replica. The
    // `ratelimit.backend` field is the selector — a stray `redis` block
    // under `backend: memory` is ignored (Config::validate already
    // guarantees a `redis` block when `backend = redis`).
    let limiter = Arc::new(match cfg.ratelimit.backend {
        RateLimitBackend::Redis => {
            let redis_cfg = cfg
                .ratelimit
                .redis
                .as_ref()
                .expect("validated: ratelimit.redis present when backend = redis");
            tracing::info!(
                target: "aibp::ratelimit",
                backend = "redis",
                "connecting shared rate-limit backend"
            );
            aibp_redis::warn_on_credential_shadowing(redis_cfg);
            // A Redis that is unreachable HERE does not stop the boot: the
            // listeners must bind whether or not the shared counters are
            // reachable, and the store degrades to per-replica counting
            // and re-attaches on its own.
            let (store, degraded) = RedisStore::connect_or_attach_later(redis_cfg)
                .await
                .map_err(|e| {
                    anyhow::anyhow!("redis rate-limit connect failed (ratelimit.redis): {e}")
                })?;
            if let Some(e) = degraded {
                // Host and port only, never the configured URL: redis URLs
                // carry credentials. `error` is as specific as the driver
                // allows: it passes a refused `SELECT` through with the
                // server's own text, but replaces a refused AUTH with a
                // fixed "Password authentication failed", so the WARN can
                // promise the refusal and not always which setting.
                let reason = aibp_redis::failure_reason(&e);
                let endpoint = aibp_redis::endpoint_label(redis_cfg);
                if reason == "refused" {
                    tracing::warn!(
                        target: "aibp::ratelimit",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "shared rate-limit backend REFUSED the configured connection \
                         settings at startup; serving with per-replica in-memory counting \
                         (cluster limits not enforced) and retrying in the background"
                    );
                } else {
                    tracing::warn!(
                        target: "aibp::ratelimit",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "shared rate-limit backend unreachable at startup; serving with \
                         per-replica in-memory counting (cluster limits not enforced) and \
                         attaching the shared backend in the background"
                    );
                }
            }
            let store = store
                .with_conc_ttl(cfg.ratelimit.concurrency_ttl_secs)
                .with_env_namespace(&cfg.etcd.env_id)
                .with_metrics((*metrics).clone());
            Limiter::with_store(Arc::new(store))
        }
        RateLimitBackend::Memory => Limiter::new(),
    });
    let metrics_upkeep_task = {
        let metrics = metrics.clone();
        let snapshot = snapshot_handle.clone();
        tokio::spawn(run_periodic(
            cancel_rx.clone(),
            Duration::from_secs(5),
            move || {
                let metrics = metrics.clone();
                let snapshot = snapshot.clone();
                async move {
                    let result = tokio::task::spawn_blocking(move || {
                        metrics.run_upkeep();
                        // Retire the gauge series whose key is gone. These families
                        // are written only from the request (or health-check) path,
                        // and the recorder registers no idle timeout, so a deleted
                        // or rebound api key leaves a sample frozen at its last
                        // value while still claiming to describe the present.
                        let snap = snapshot.load();
                        metrics.retire_stale_gauges(|series| gauge_series_is_live(&snap, series));
                    })
                    .await;
                    if let Err(error) = result {
                        tracing::error!(%error, "metrics upkeep task failed");
                    }
                }
            },
        ))
    };
    // Cache backends (#519 B.8). The memory cache is always built
    // (in-process, cheap); the redis cache is built iff `cache.redis`
    // is configured. Which instance serves a request is selected by
    // the matched CachePolicy's `backend` field at the proxy's cache
    // gate — `cache.backend` no longer picks a single global cache.
    // It still fails fast on the contradictory `backend = redis`
    // without a `cache.redis` block, so old configs that relied on it
    // surface the misconfiguration at boot instead of per request.
    if cfg.cache.backend == CacheBackend::Redis && cfg.cache.redis.is_none() {
        anyhow::bail!("cache.backend = redis but cache.redis missing");
    }
    // ONE failure policy for the whole cache subsystem. The exact-KV and
    // vector-search stores below open separate connections to the same
    // `cache.redis` — deliberately, so they do not serialize on one
    // pipeline — but a single chat request touches both twice (lookup,
    // lookup, write, write). A breaker per connection therefore let one
    // request pay the command budget four times over while Redis was
    // black-holed; sharing the policy makes the first failure
    // short-circuit the rest of the request. The rate-limit store reads
    // a different config block and keeps its own.
    //
    // The config and its policy travel as one value so the two stores
    // cannot be built from the same block under different policies —
    // which is the whole defect, and it reads as ordinary wiring.
    let cache_redis = cfg
        .cache
        .redis
        .as_ref()
        .map(|c| (c, aibp_cache::FailurePolicy::new(c)));
    // A Redis that is unreachable HERE does not stop the boot either.
    // The cache's whole failure contract is already a miss — every
    // operation on both stores fails open to one — and a RUNNING gateway
    // rides out an unbounded cache-Redis outage that way, so a boot that
    // exited instead was the odd one out. It also took down precisely the
    // deployment this release is fixing: `config.example.yaml` says the
    // rate limiter may point at the same Redis as the cache, and with
    // both blocks on one unreachable server the limiter degraded
    // correctly and then the cache killed the process anyway.
    let exact_slot = aibp_redis::ConnSlot::empty();
    if let Some(redis_cfg) = cache_redis.as_ref() {
        aibp_redis::warn_on_credential_shadowing(redis_cfg.0);
    }
    let redis_cache: Option<Arc<dyn Cache>> = cache_redis.as_ref().map(|_| {
        Arc::new(
            aibp_cache::RedisCache::with_slot(exact_slot.clone())
                .with_env_namespace(&cfg.etcd.env_id)
                .with_metrics((*metrics).clone()),
        ) as Arc<dyn Cache>
    });
    let cache_backends = CacheBackends::new(Arc::new(MemoryCache::with_defaults()), redis_cache);
    if let Some((redis_cfg, policy)) = &cache_redis {
        tracing::info!(target: "aibp::cache", backend = "redis", "connecting cache backend");
        // Cluster mode has no vector search yet, so nothing is ever
        // published into the semantic cell there.
        let semantic_cell = (redis_cfg.mode != aibp_core::RedisMode::Cluster)
            .then(|| cache_backends.semantic_redis_cell());
        if semantic_cell.is_none() {
            tracing::warn!(
                target: "aibp::cache",
                "cache.redis is in cluster mode; semantic matching on backend=redis \
                 policies is not supported yet and stays exact-only"
            );
        }
        match attach_cache_backends(
            &exact_slot,
            semantic_cell.as_deref(),
            redis_cfg,
            policy,
            &cfg.etcd.env_id,
            &metrics,
        )
        .await
        {
            Ok(CacheAttach::Settled) => {}
            // The exact half is up, so `backend: redis` policies are
            // being served — but the vector-search question has not been
            // answered, and dropping it here would mean exact-only for
            // the life of the process on a server that may well support
            // it. A task carries on asking.
            Ok(CacheAttach::SemanticPending) => {
                tracing::warn!(
                    target: "aibp::cache",
                    backend = "redis",
                    endpoint = %aibp_redis::endpoint_label(redis_cfg),
                    "cache.redis connected but the vector-search probe did not \
                     complete; semantic matching on backend=redis policies stays \
                     exact-only until it does, and is retried in the background"
                );
                spawn_cache_attach(
                    exact_slot.clone(),
                    semantic_cell,
                    (*redis_cfg).clone(),
                    policy.clone(),
                    cfg.etcd.env_id.clone(),
                    (*metrics).clone(),
                );
            }
            // A config the process rejected by ITSELF is still fatal:
            // retrying a typo'd `ca_file` forever would leave the gateway
            // healthy and permanently uncached, which is worse than the
            // boot failure it replaced. A server that answered and
            // refused is degraded around instead — it can be corrected
            // server-side while this gateway keeps serving.
            Err(e) if aibp_redis::is_boot_fatal(&e) => {
                anyhow::bail!("redis cache connect failed (cache.redis): {e}");
            }
            Err(e) => {
                // `error` is as specific as the driver allows — see the
                // rate-limit site above.
                let reason = aibp_redis::failure_reason(&e);
                let endpoint = aibp_redis::endpoint_label(redis_cfg);
                if reason == "refused" {
                    tracing::warn!(
                        target: "aibp::cache",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "cache backend REFUSED the configured connection settings at \
                         startup; serving with backend=redis cache policies treated as \
                         misses and retrying in the background"
                    );
                } else {
                    tracing::warn!(
                        target: "aibp::cache",
                        backend = "redis",
                        %endpoint,
                        %reason,
                        error = %e,
                        "cache backend unreachable at startup; serving with backend=redis \
                         cache policies treated as misses and attaching in the background"
                    );
                }
                spawn_cache_attach(
                    exact_slot.clone(),
                    semantic_cell,
                    (*redis_cfg).clone(),
                    policy.clone(),
                    cfg.etcd.env_id.clone(),
                    (*metrics).clone(),
                );
            }
        }
    }
    let cache = Some(cache_backends);

    let mut proxy_state = ProxyState::with_components(
        snapshot_handle.clone(),
        hub.clone(),
        limiter.clone(),
        metrics.clone(),
        cache.clone(),
        &cfg.proxy,
    );
    // Wire the prometheus emit/drop counters into the sink (#408)
    // so a real DP scrape surfaces UsageEvent throughput without
    // needing cp-api or an OTLP receiver in the loop.
    proxy_state = proxy_state.with_usage_sink(usage_sink.with_metrics((*metrics).clone()));
    // OTLP exports report the configured service name as `service.name`.
    proxy_state
        .otlp_fan_out
        .set_service_name(&cfg.observability.service_name);
    // AIBP-Cloud#1045: operator UA→client_type rules. Compile errors are
    // boot-fatal — a dropped rule would silently misattribute traffic.
    let client_classifier =
        aibp_obs::ClientTypeClassifier::compile(&cfg.observability.metrics.client_type_rules)
            .map_err(|e| anyhow::anyhow!(e))?;
    proxy_state = proxy_state.with_client_classifier(Arc::new(client_classifier));
    proxy_state = proxy_state.with_default_retries(cfg.upstream.retries);
    proxy_state =
        proxy_state.with_default_timeouts(cfg.upstream.timeout_ms, cfg.upstream.stream_timeout_ms);
    // Live guardrail index: resolves per-request chains from
    // attachment scope + priority, rebuilding lazily whenever the
    // etcd watch supervisor stores a fresh snapshot. Dashboard
    // mutations (`/guardrails` and `/guardrail_attachments` CRUD)
    // take effect within one watch tick. Empty attachment table →
    // every resolved chain is empty (no-op). See
    // `aibp_guardrails::LiveGuardrailIndex`.
    //
    // `bedrock_endpoint_url` is the deployment-wide override for
    // kind=bedrock guardrails; empty string is normalized to
