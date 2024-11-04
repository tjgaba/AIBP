//! Per-model health tracking for the admin `/admin/v1/health` endpoint.
//!
//! Tracks consecutive upstream failures per model name. The state machine
//! progresses as follows:
//!
//! ```text
//!  Healthy (0) ──[4+ failures]──► Degraded (1) ──[8+ failures]──► Down (2)
//!     ▲                               │                               │
//!     └─────────[any success]─────────┴───────────────────────────────┘
//! ```
//!
//! Thresholds are conservative — a temporary blip doesn't flip a model to
//! Down. Operators can query the health endpoint to see which models are
//! under stress without waiting for a full outage.

use dashmap::DashMap;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AibpSnapshot, RoutingStrategy};
use aibp_obs::{DeploymentLabels, DeploymentState, Metrics, RequestOutcome};
use axum::http::header::{HeaderName, HeaderValue, CONTENT_TYPE};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

static X_CONTENT_TYPE_OPTIONS: HeaderName = HeaderName::from_static("x-content-type-options");
static NOSNIFF: HeaderValue = HeaderValue::from_static("nosniff");
static TEXT_PLAIN_UTF8: HeaderValue = HeaderValue::from_static("text/plain; charset=utf-8");

#[derive(Debug, Default)]
pub struct LivezState {
    shutting_down: AtomicBool,
    /// Requests currently being served on the proxy listener, raised and
    /// lowered by the telemetry middleware's RAII guard. Read by the
    /// shutdown coordinator to decide when closing the listener can no
    /// longer interrupt anything, and reported on the drain heartbeat so
    /// an operator can watch the tail empty; a streaming response keeps
    /// its slot for as long as bytes may still flow.
    in_flight: AtomicUsize,
    /// Downstream connections currently open on the proxy listener,
    /// raised and lowered by the acceptor's RAII guard. Distinct from
    /// `in_flight` and not derivable from it: a pooled connection sitting
    /// idle carries no request, and during a drain a count that stays up
    /// while `in_flight` falls is what tells an operator the load
    /// balancer has not stopped routing here yet (AIBP-Cloud#1394).
    connections: AtomicUsize,
}

impl LivezState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark_shutting_down(&self) {
        self.shutting_down.store(true, Ordering::Relaxed);
    }

    /// Raise the in-flight count. Pair with [`Self::leave`]; the proxy
    /// does that through a `Drop` guard so a cancelled request still
    /// lowers the count it raised.
    pub fn enter(&self) {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
    }

    /// Lower the in-flight count, saturating at zero so an unpaired
    /// decrement cannot wrap the counter and wedge the drain.
    pub fn leave(&self) {
        let _ = self
            .in_flight
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
    }

    /// Requests in flight right now.
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Raise the open-connection count. Pair with
    /// [`Self::connection_closed`]; the acceptor does that through a
    /// `Drop` guard carried by the accepted stream.
    pub fn connection_opened(&self) {
        self.connections.fetch_add(1, Ordering::Relaxed);
    }

    /// Lower the open-connection count, saturating at zero for the same
    /// reason [`Self::leave`] does.
    pub fn connection_closed(&self) {
        let _ = self
            .connections
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(1))
            });
    }

    /// Downstream connections open right now.
    pub fn open_connections(&self) -> usize {
        self.connections.load(Ordering::Relaxed)
    }

    fn shutdown_check(&self) -> Result<(), &'static str> {
        if self.shutting_down.load(Ordering::Relaxed) {
            Err("process is shutting down")
        } else {
            Ok(())
        }
    }

    /// Whether graceful shutdown has been signalled. Used by `/readyz` to
    /// drain traffic before the process exits.
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Relaxed)
    }
}

/// Decide whether config availability blocks readiness. `last_apply_age` is
/// the time since the config watch last applied an event; `None` means no
/// apply yet — still starting up, or restarted with no usable snapshot
/// cache. Returns `Some(reason)` when the instance cannot serve, `None`
/// when it can.
///
/// The *age* is deliberately not an input. It measures time since the last
/// config **event**, and an environment whose resources are not changing
/// produces none — so a threshold on it reports a healthy gateway as
/// unready once the environment goes quiet, which for most deployments is
/// the steady state. `/readyz` previously blocked past 300s and took every
/// replica out of its Service five minutes after a deployment went idle.
///
/// Nor is readiness the right lever for the case that threshold was aimed
/// at. A genuinely wedged watch is a property of the config source, so it
/// hits every replica at once: withdrawing them all converts "serving the
/// last accepted config" into a total outage, with no healthy instance to
/// shift traffic to. Config freshness stays observable — and alertable —
/// on `/status/config` and the `aibp_config_*` metrics.
pub fn config_readiness_block(last_apply_age: Option<Duration>) -> Option<&'static str> {
    match last_apply_age {
        None => Some("config not yet applied"),
        Some(_) => None,
    }
}

/// `GET /livez` — process liveness: should this instance be RESTARTED?
///
/// Answering at all is the check. The listener is bound and the runtime
/// is servicing requests, which is the whole of what a liveness probe
/// decides, so this never fails.
///
/// A draining instance answers `200` like any other. Draining is
/// deliberate work, not a fault: an instance that has been told to shut
/// down is finishing the requests it already accepted, and restarting it
/// kills exactly those. That is what a failing liveness probe asks a
/// platform to do, which is why "stop sending traffic here" belongs on
/// [`readyz_response`] instead — the two questions are what separates
/// the endpoints, and answering both with the drain state collapses them
/// into one.
///
/// The platform is not the only caller that matters: the gateway also
/// runs as a single container under docker or systemd, where a
/// supervisor watching this endpoint would restart a healthy draining
/// process mid-flight.
///
/// [`LivezState`] is deliberately not a parameter. The drain state is the
/// one thing this answer must not depend on, and not taking it is a
/// stronger guarantee than a comment saying so.
pub fn livez_response(verbose: bool) -> Response {
    let headers = [
        (CONTENT_TYPE, TEXT_PLAIN_UTF8.clone()),
        (X_CONTENT_TYPE_OPTIONS.clone(), NOSNIFF.clone()),
    ];

    if !verbose {
        return (StatusCode::OK, headers, "ok").into_response();
    }

    (StatusCode::OK, headers, "[+]ping ok\nlivez check passed\n").into_response()
}

/// `GET /readyz` — readiness (traffic eligibility), distinct from `/livez`
/// (process liveness). Returns 503 while draining (graceful shutdown) or
/// while config isn't fresh (still starting up, or a wedged watch), so
/// Kubernetes keeps the instance out of the Service endpoints until it can
/// actually serve. `config_block` is the result of
/// [`config_readiness_block`]; pass `None` when no freshness signal is
/// wired (readiness then gates on shutdown only).
pub fn readyz_response(
    livez: &LivezState,
    config_block: Option<&'static str>,
    verbose: bool,
) -> Response {
    let mut body = String::new();
    let mut failed = false;

    match livez.shutdown_check() {
        Ok(()) => body.push_str("[+]shutdown ok\n"),
        Err(_) => {
            failed = true;
            body.push_str("[-]shutdown failed: draining\n");
        }
    }
    match config_block {
        None => body.push_str("[+]config ok\n"),
        Some(_) => {
            failed = true;
            body.push_str("[-]config failed: not ready\n");
        }
    }

    let headers = [
        (CONTENT_TYPE, TEXT_PLAIN_UTF8.clone()),
        (X_CONTENT_TYPE_OPTIONS.clone(), NOSNIFF.clone()),
    ];

    if failed {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            headers,
            format!("{body}readyz check failed"),
        )
            .into_response();
    }

    if !verbose {
        return (StatusCode::OK, headers, "ok").into_response();
    }

    (
        StatusCode::OK,
        headers,
        format!("{body}readyz check passed\n"),
    )
        .into_response()
}

/// Numeric health level reported by the API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(into = "u8")]
pub enum HealthLevel {
    /// No recent failures — serving normally.
    Healthy,
    /// Between `DEGRADED_THRESHOLD` and `DOWN_THRESHOLD` consecutive failures.
    Degraded,
    /// At or beyond `DOWN_THRESHOLD` consecutive failures.
    Down,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeStatus {
    Healthy,
    Unhealthy,
    Cooldown,
    NotApplicable,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RuntimeStatusSnapshot {
    pub status: RuntimeStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooldown_until: Option<SystemTime>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_checked_at: Option<SystemTime>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_check_status: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_reason: Option<String>,
}

impl Default for RuntimeStatusSnapshot {
    fn default() -> Self {
        Self {
            status: RuntimeStatus::Healthy,
            cooldown_until: None,
            last_checked_at: None,
            last_check_status: None,
            status_reason: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct RuntimeEntry {
    unhealthy: bool,
    cooldown_until: Option<SystemTime>,
    last_checked_at: Option<SystemTime>,
    last_check_status: Option<u16>,
    status_reason: Option<String>,
    /// Last value published to the `aibp_deployment_state` gauge for this
    /// target, so [`ModelRuntimeStatusTracker::sync_deployment_state`] can
    /// skip a write when nothing changed. `None` = never published.
    emitted_state: Option<DeploymentState>,
}

impl RuntimeEntry {
    /// Serving state as the router sees it: a target that is cooling down,
    /// or that its background check has marked unhealthy, is out of
    /// rotation ([`ModelRuntimeStatusTracker::should_skip_for_routing`]).
    ///
    /// The gauge is derived from this — never from "did we just observe a
    /// transition". A cooldown lapses on its own with nothing calling back
    /// into the tracker, so an edge-triggered gauge misses the recovery and
    /// pins the target at Down forever.
    fn deployment_state(&self, now: SystemTime) -> DeploymentState {
        if self.unhealthy || self.cooldown_until.is_some_and(|until| until > now) {
            DeploymentState::Down
        } else {
            DeploymentState::Healthy
        }
    }

    fn snapshot(&self, now: SystemTime, stale_after: Option<Duration>) -> RuntimeStatusSnapshot {
        let cooldown_until = self.cooldown_until.filter(|until| *until > now);
        let unhealthy = self.unhealthy && !self.is_stale(now, stale_after);
        let status = if cooldown_until.is_some() {
            RuntimeStatus::Cooldown
        } else if unhealthy {
            RuntimeStatus::Unhealthy
        } else {
            RuntimeStatus::Healthy
        };
        RuntimeStatusSnapshot {
            status,
            cooldown_until,
            last_checked_at: self.last_checked_at,
            last_check_status: self.last_check_status,
            status_reason: self.status_reason.clone(),
        }
    }

    fn is_stale(&self, now: SystemTime, stale_after: Option<Duration>) -> bool {
        let Some(stale_after) = stale_after else {
            return false;
        };
        let Some(last_checked_at) = self.last_checked_at else {
            return false;
        };
        match now.duration_since(last_checked_at) {
            Ok(elapsed) => elapsed > stale_after,
            Err(_) => false,
        }
    }
}

impl From<HealthLevel> for u8 {
    fn from(h: HealthLevel) -> u8 {
        match h {
            HealthLevel::Healthy => 0,
            HealthLevel::Degraded => 1,
            HealthLevel::Down => 2,
        }
    }
}

/// Consecutive failures required to enter Degraded.
const DEGRADED_THRESHOLD: u32 = 4;
/// Consecutive failures required to enter Down.
const DOWN_THRESHOLD: u32 = 8;

struct Entry {
    consecutive_failures: AtomicU32,
}

impl Default for Entry {
    fn default() -> Self {
        Self {
            consecutive_failures: AtomicU32::new(0),
        }
    }
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entry")
            .field(
                "consecutive_failures",
                &self.consecutive_failures.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl Entry {
    fn level(&self) -> HealthLevel {
        let n = self.consecutive_failures.load(Ordering::Relaxed);
        if n >= DOWN_THRESHOLD {
            HealthLevel::Down
        } else if n >= DEGRADED_THRESHOLD {
            HealthLevel::Degraded
        } else {
            HealthLevel::Healthy
        }
    }

    fn on_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
    }

    fn on_failure(&self) {
        // Cap at DOWN_THRESHOLD + 1 so the counter doesn't overflow on long
        // outages while still being distinguishable from a down-threshold hit.
        let prev = self.consecutive_failures.fetch_add(1, Ordering::Relaxed);
        if prev > DOWN_THRESHOLD {
            self.consecutive_failures
                .store(DOWN_THRESHOLD + 1, Ordering::Relaxed);
        }
    }
}

/// Version-gated answer to "does any configured consumer depend on the
/// exact per-request bookkeeping write path?"
///
/// Three predicates, all derived from the live snapshot:
/// - a Model routes with `least_busy` (reads the in-flight counters,
///   `crate::routing::order_attempts_by_metric`)
/// - a Model routes with `least_latency` (reads the latency EWMA)
/// - a Model has background health checks enabled (the background
///   checker and the health surface observe tracker state)
///
/// While **any** predicate holds, every bookkeeping method below runs its
/// historical write path unchanged, so configured deployments keep
/// byte-identical behavior. Only when none holds do the trackers take the
/// cheap read-first paths — writes whose consumers provably don't exist.
///
/// Two tiers, both packed with their key into one atomic so a pair can
/// never be observed torn. The hot tier is keyed on the snapshot version:
/// one relaxed load answers "nothing has changed at all". When that
/// misses, the `models` table generation answers "nothing THIS reads has
/// changed" — a write to any other resource kind then costs one snapshot
/// load and restamps the hot tier rather than rescanning every model.
/// Before AIBP-Cloud#1542 the version was the only key, so every API-key
/// edit rescanned the whole model table on the next request.
///
/// A racing store between a key read and the table walk can cache bits
/// against a stale key; the next call detects the mismatch and
/// recomputes, so the value converges immediately.
#[derive(Debug)]
pub struct BookkeepingFlags {
    snapshot: SnapshotHandle<AibpSnapshot>,
    /// `(snapshot version << 3) | predicate bits`, or [`UNCOMPUTED`].
    packed: AtomicU64,
    /// `(models table generation << 3) | predicate bits`, or
    /// [`UNCOMPUTED`].
    packed_by_generation: AtomicU64,
    /// Walks of the model table. The observable behind "an unrelated
    /// configuration write does not rescan every model".
    scans: AtomicU64,
}

const FLAG_LEAST_BUSY: u64 = 1;
const FLAG_LEAST_LATENCY: u64 = 1 << 1;
const FLAG_HEALTH_CHECKS: u64 = 1 << 2;
const FLAG_BITS: u64 = 0b111;
const UNCOMPUTED: u64 = u64::MAX;

impl BookkeepingFlags {
    pub fn new(snapshot: SnapshotHandle<AibpSnapshot>) -> Arc<Self> {
        Arc::new(Self {
            snapshot,
            packed: AtomicU64::new(UNCOMPUTED),
            packed_by_generation: AtomicU64::new(UNCOMPUTED),
            scans: AtomicU64::new(0),
        })
    }

    /// True when any predicate holds — the trackers then use their
    /// historical write paths.
    pub fn any_active(&self) -> bool {
        self.bits() != 0
    }

    /// Model-table walks run so far.
    #[cfg(test)]
    fn scans(&self) -> u64 {
        self.scans.load(Ordering::Relaxed)
    }

    fn bits(&self) -> u64 {
        let ver = self.snapshot.version();
        let packed = self.packed.load(Ordering::Relaxed);
        if packed != UNCOMPUTED && packed >> 3 == ver {
            return packed & FLAG_BITS;
        }
        let snap = self.snapshot.load();
        let generation = snap.models.generation();
        let by_generation = self.packed_by_generation.load(Ordering::Relaxed);
        if by_generation != UNCOMPUTED && by_generation >> 3 == generation {
            // Some other table moved. The predicates read `models` only,
            // so the answer stands — restamp it under the new version so
            // the next call takes the one-load path again.
            let bits = by_generation & FLAG_BITS;
            self.packed.store((ver << 3) | bits, Ordering::Relaxed);
            return bits;
        }
        self.scans.fetch_add(1, Ordering::Relaxed);
        let mut bits = 0;
        for entry in snap.models.entries() {
            let m = &entry.value;
            if let Some(routing) = &m.routing {
                match routing.strategy {
                    RoutingStrategy::LeastBusy => bits |= FLAG_LEAST_BUSY,
                    RoutingStrategy::LeastLatency => bits |= FLAG_LEAST_LATENCY,
                    _ => {}
                }
            }
            if m.background_model_check.as_ref().is_some_and(|c| c.enabled) {
                bits |= FLAG_HEALTH_CHECKS;
            }
        }
        self.packed_by_generation
            .store((generation << 3) | bits, Ordering::Relaxed);
        self.packed.store((ver << 3) | bits, Ordering::Relaxed);
        bits
    }
}

/// Shared tracker — one per `ProxyState`, cloned cheaply via `Arc`.
#[derive(Default, Debug)]
pub struct HealthTracker {
    entries: DashMap<String, Entry>,
    /// `None` (tests, lightweight constructors) means "assume active":
    /// the historical write path always runs. The production bootstrap
    /// wires the shared [`BookkeepingFlags`].
    flags: Option<Arc<BookkeepingFlags>>,
}

/// Smoothing factor for the per-target latency EWMA. Higher = more weight on
/// the most recent sample (faster reaction to a slowing upstream), lower =
/// smoother. 0.3 balances reacting to a real regression against per-request
/// jitter, roughly matching LiteLLM's last-10-samples moving average.
const LATENCY_EWMA_ALPHA: f64 = 0.3;

/// Minimum gap between two `routing candidate excluded` lines for the same
/// (target, reason). The exclusion happens on the per-request routing path,
/// so an unthrottled line would be one log per request for as long as a
/// target stays out of rotation — on a busy gateway that is a flood, and a
/// flood is what gets a diagnostic turned off before the incident that
/// needs it.
const EXCLUSION_LOG_INTERVAL: Duration = Duration::from_secs(60);

