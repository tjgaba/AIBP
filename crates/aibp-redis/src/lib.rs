//! Shared Redis connection layer for the response cache
//! ([`aibp-cache`]) and the shared rate-limit counter store
//! ([`aibp-ratelimit`]).
//!
//! Both subsystems used to hold a single-node [`ConnectionManager`]
//! directly. This crate factors the connection out behind one
//! [`RedisConn`] so the operator can pick the topology with
//! `redis.mode` — `single`, `cluster`, or `sentinel` — and both
//! subsystems support all three without each re-implementing the
//! dispatch (and drifting apart).
//!
//! A live connection is obtained per operation via
//! [`RedisConn::acquire`], which yields a [`RedisConnHandle`] that
//! implements [`redis::aio::ConnectionLike`], so existing call sites
//! keep running `Script::invoke_async`/`cmd().query_async` against it
//! unchanged.
//!
//! - **single** — a [`ConnectionManager`] (transparent reconnect). The
//!   handle is a cheap clone; `acquire` never fails.
//! - **cluster** — a [`cluster_async::ClusterConnection`] that discovers
//!   the slot topology and reconnects internally. The handle is a cheap
//!   clone; `acquire` never fails. NOTE: scripts that touch multiple keys
//!   must declare a key carrying the bucket hash tag so the `EVAL` routes
//!   to the slot owning every key it touches — callers are responsible
//!   for that (see `aibp-ratelimit`).
//! - **sentinel** — a [`SentinelClient`] that resolves the current master
//!   for `master_name`. `redis` 0.27 has no auto-reconnecting sentinel
//!   connection, so on a master failover the cached connection breaks;
//!   [`RedisConn::note_error`] drops it and the next `acquire` re-resolves
//!   the new master through the sentinels.
//!
//! # Bounded failure
//!
//! Every consumer of this layer fails **open** on a Redis error — the
//! rate limiter degrades to per-replica counters, the caches to a miss —
//! but that only helps if the error *arrives*. A peer that stops
//! answering without closing the socket (host down, network partition, a
//! stopped container) leaves a command blocked on TCP retransmission for
//! minutes, so the fallback is never reached and the request hangs.
//!
//! Two mechanisms, both applied here so no consumer can forget them:
//!
//! - **A timeout on every command and every connection attempt**, from
//!   `redis.timeout_secs` (default 5s). It is set natively on the driver
//!   for all three topologies *and* enforced around each command, because
//!   the native response timeout does not cover time spent waiting on the
//!   connection manager's own in-progress reconnect — which is where the
//!   remaining unbounded wait lived.
//! - **A cool-off breaker, shared per subsystem.** Paying the timeout on *every* request during
//!   an outage is still a several-second latency floor for as long as the
//!   outage lasts. After a connectivity failure the subsystem is held
//!   open for [`BREAKER_WINDOW`] — 30s, long enough to span an upstream
//!   call so a request's cache write is still covered by the cool-off its
//!   cache read opened; commands issued inside that window
//!   return an error immediately, with no round trip, so each consumer's
//!   existing fail-open branch runs at once.
//! - **A background prober closes it.** Opening the breaker starts a task
//!   that PINGs Redis when the window expires, closes the breaker on
//!   success and re-arms the window on failure. Business commands keep
//!   short-circuiting until it closes, so none of them is ever the
//!   half-open probe: a probe that lands on a still-unreachable Redis
//!   pays the full command budget, and during a minutes-long outage that
//!   is one request per window paying it for nothing. The recovery
//!   latency is unchanged — the breaker still closes within one window of
//!   Redis coming back — it is simply no longer billed to a caller.
//!   What a PING proves is narrower than what the old probe proved,
//!   because the old probe was a real command: a server that answers
//!   PING while the operations this subsystem actually runs keep timing
//!   out (a loaded vector search, a partly-down cluster) closes the
//!   breaker, and the commands behind it each pay one budget until the
//!   first failure re-opens it. That is one window's worth of concurrent
//!   commands rather than one command — bounded, and the alternative is
//!   billing a caller for detection on every window of every outage.
//!
//! The same reasoning applies to the connection a subsystem opens at
//! **boot**, which nothing else bounds: [`connect_bounded`] spends at
//! most one budget there, because the driver's own retry schedule for
//! the initial connect is measured in minutes and boot holds the
//! listeners closed while it runs.
//!
//! The breaker belongs to a **subsystem**, not to a connection — see
//! [`FailurePolicy`]. A subsystem may hold several connections (the cache
//! holds two: exact-KV and vector search) and one request touches all of
//! them, so a per-connection breaker let a single request pay the budget
//! once per connection.
//!
//! Breaker short-circuits are ordinary `Err`s, so they are counted by the
//! consumers' existing `aibp_redis_failures_total{operation=...}` calls
//! with no new metric.

use std::sync::Arc;
use std::time::{Duration, Instant};

use aibp_core::{RedisConnConfig, RedisMode};
use redis::aio::{
    ConnectionLike, ConnectionManager, ConnectionManagerConfig, MultiplexedConnection,
};
use redis::cluster::ClusterClient;
use redis::cluster_async::ClusterConnection;
use redis::sentinel::{SentinelClient, SentinelNodeConnectionInfo, SentinelServerType};
use redis::{AsyncConnectionConfig, IntoConnectionInfo, RedisResult};
use tokio::sync::Mutex;

/// How long commands short-circuit after a connectivity failure. Fixed,
/// not configurable: it trades at most this much staleness (a Redis that
/// recovered mid-window is not noticed until the window ends) for a hard
/// ceiling on how often a request pays the full timeout during an outage.
///
/// Sized to outlast an upstream call, not to be a small multiple of the
/// command budget. A request's cache read and its cache write straddle
/// the upstream leg, so a window shorter than that leg leaves the write
/// to find the cool-off expired and pay the budget a second time — which
/// is what a 5s window did, since the non-streaming completions this
/// cache stores routinely take longer than that.
pub const BREAKER_WINDOW: Duration = Duration::from_secs(30);

/// A [`RedisConn`] that may not exist yet, shared by every operation of
/// one subsystem.
///
/// A Redis that is unreachable when the gateway starts must not keep it
/// from binding its listeners, so a subsystem carries on with the slot
/// empty and a background task fills it in when Redis answers. An empty
/// slot is the state a mid-flight outage already puts the subsystem in —
/// every operation gets a connectivity error and runs its existing
/// fail-open branch — which is why no consumer needs a branch of its own
/// for it.
///
/// `ArcSwapOption` rather than a lock around the value: cloning a
/// `RedisConn` out per operation is a deep clone of the driver's
/// connection info (host, username, password), and [`RedisConn::acquire`]
/// already makes one of those internally.
#[derive(Clone)]
pub struct ConnSlot(Arc<arc_swap::ArcSwapOption<RedisConn>>);

impl ConnSlot {
    pub fn filled(conn: RedisConn) -> Self {
        Self(Arc::new(arc_swap::ArcSwapOption::from_pointee(conn)))
    }

    pub fn empty() -> Self {
        Self(Arc::new(arc_swap::ArcSwapOption::empty()))
    }

    pub fn attach(&self, conn: RedisConn) {
        self.0.store(Some(Arc::new(conn)));
    }

    /// Whether a connection has landed, so a retry loop does not re-dial
    /// a slot it already filled.
    pub fn is_attached(&self) -> bool {
        self.get().is_some()
    }

    fn get(&self) -> Option<Arc<RedisConn>> {
        self.0.load_full()
    }

    /// A live handle, or the error that makes the caller fail open.
    pub async fn acquire(&self) -> RedisResult<RedisConnHandle> {
        match self.get() {
            Some(conn) => conn.acquire().await,
            None => Err(not_connected_error()),
        }
    }

    /// [`RedisConn::note_error`] on the connection if there is one.
    pub async fn note_error(&self) {
        if let Some(conn) = self.get() {
            conn.note_error().await;
        }
    }
}

/// A long-lived Redis client handle. Cheap to [`Clone`] (every variant is
/// `Arc`-backed). Build one with [`connect`].
#[derive(Clone)]
pub struct RedisConn {
    inner: ConnKind,
    guard: Arc<Guard>,
}

// `Single` (the hot, common path) is the largest variant; boxing it to
// equalize variant size would add an allocation to the common case to
// shrink the rarer ones — not worth it for a handful of instances.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
enum ConnKind {
    Single(ConnectionManager),
    Cluster(ClusterConnection),
    Sentinel(SentinelPool),
}

/// Sentinel client plus the most recently resolved master connection.
/// The cache is cleared on error ([`RedisConn::note_error`]) so the next
/// [`RedisConn::acquire`] re-discovers the master after a failover.
#[derive(Clone)]
pub struct SentinelPool {
    client: Arc<Mutex<SentinelClient>>,
    cached: Arc<Mutex<Option<MultiplexedConnection>>>,
    /// Budget for one master discovery, which is NOT one round trip: the
    /// client library walks the sentinels **serially** and applies no
    /// timeout of its own to the sentinel hops, so a single budget for
    /// the whole walk would let one unreachable sentinel consume it and
    /// starve the healthy ones — they would never be tried, and the
    /// master would never resolve even with quorum intact. One budget per
    /// sentinel, plus one for the master connection that follows.
    discovery_timeout: Duration,
}

/// A live connection usable for one or more operations. Implements
/// [`ConnectionLike`] by delegating to the underlying connection, with
/// the timeout and breaker of the [`RedisConn`] it came from applied to
/// every command.
pub struct RedisConnHandle {
    inner: HandleKind,
    guard: Arc<Guard>,
}

#[allow(clippy::large_enum_variant)]
enum HandleKind {
    Single(ConnectionManager),
    Cluster(ClusterConnection),
    Sentinel(MultiplexedConnection),
}

/// One command budget and one breaker. Reached through [`FailurePolicy`],
/// which is what decides how widely it is shared.
struct Guard {
    timeout: Duration,
    breaker: Breaker,
    /// A connection the background prober tests Redis on while the breaker
    /// is open, registered by the first [`connect_with`] against this
    /// policy. Every connection a subsystem opens addresses the same
    /// server, so one of them answers for all of them — and the prober
    /// must hold its own handle because the `RedisConn`s it belongs to
    /// are not reachable from here.
    prober: std::sync::Mutex<Option<ConnKind>>,
}

/// The failure policy of one Redis **subsystem**: a command budget and a
/// cool-off window shared by every connection that subsystem opens.
///
/// A subsystem is the unit that fails open together, and it is not the
/// same thing as a connection. The cache is one subsystem holding two
/// connections — exact-KV and vector search — and a single chat request
/// touches both twice: exact lookup, semantic lookup, exact write,
/// semantic write. With a breaker per connection each of those four
/// operations found a breaker that no earlier operation had opened, so
/// one request against a black-holed Redis paid the budget four times
/// (measured: 20s at the default 5s budget). Sharing the policy makes the
/// first failure short-circuit the operations that follow it inside the
/// cool-off window.
///
/// The two lookups run back to back, but the two writes run after the
/// upstream call, so this holds for a whole request only while
/// [`BREAKER_WINDOW`] outlasts that upstream leg — which is why the
/// window is 30s rather than a small multiple of the budget. A request
/// whose upstream call runs longer than the window still finds it
/// expired and pays a second budget on the write that follows.
///
/// Sharing the policy does NOT share the connection: the two cache
/// connections stay separate so they do not serialize on one pipeline.
///
/// One policy per `redis:` config block. The rate limiter reads a
/// different block and is a different subsystem, so it holds its own —
/// a Redis outage that is really one outage still costs a request one
/// budget for the cache and one for the limiter, which is the price of
/// letting the two degrade independently.
#[derive(Clone)]
pub struct FailurePolicy(Arc<Guard>);

impl FailurePolicy {
    /// Build the policy for one `redis:` config block. Pass the same
    /// value to every [`connect_with`] call for that block.
    pub fn new(cfg: &RedisConnConfig) -> Self {
        Self(Arc::new(Guard {
            // `validate` rejects 0, but this type is constructible from a
            // hand-built config in tests; clamping keeps "no budget at
            // all" unreachable rather than merely unconfigurable.
            timeout: Duration::from_secs(cfg.timeout_secs.max(1)),
            breaker: Breaker::new(BREAKER_WINDOW),
            prober: std::sync::Mutex::new(None),
        }))
    }
}

impl Guard {
    /// Run one Redis operation under the breaker and the command budget.
    ///
    /// A success closes the breaker; a *connectivity* failure or a
    /// timeout opens it. A failure the server itself reported (a script
    /// error, `WRONGTYPE`, an ACL refusal) is returned untouched — Redis
    /// answered, so short-circuiting the subsystem's next half minute of
    /// traffic would be wrong.
    async fn run<T>(
        guard: &Arc<Self>,
        fut: impl std::future::Future<Output = RedisResult<T>>,
    ) -> RedisResult<T> {
        Self::run_with(guard, guard.timeout, fut).await
    }

    /// [`Guard::run`] with a budget other than the per-command one. Only
    /// sentinel master discovery uses it — see [`SentinelPool`].
    async fn run_with<T>(
        guard: &Arc<Self>,
        budget: Duration,
        fut: impl std::future::Future<Output = RedisResult<T>>,
    ) -> RedisResult<T> {
        // The generation `admit` returns is read before the await, because
        // a command already in flight when the outage began can land its
        // success after a *concurrent* command opened the breaker, and
        // closing on that stale evidence would send the requests behind it
        // back into the full budget.
        let Some(seen) = guard.breaker.admit() else {
            return Err(breaker_open_error());
        };
        match tokio::time::timeout(budget, fut).await {
            Ok(Ok(v)) => {
                guard.breaker.close_unless_reopened(seen);
                Ok(v)
            }
            Ok(Err(e)) => {
                // `is_io_error` is the whole test: `is_timeout` and
                // `is_connection_dropped` are strict subsets of it, and
                // the connectivity errors that are NOT io errors —
                // `ClusterConnectionNotFound`, `MasterNameNotFoundBySentinel`
                // — return instantly, so the caller already failed open
                // without paying anything and has nothing to cool off from.
                if e.is_io_error() {
                    Self::trip(guard);
                }
                Err(e)
            }
            Err(_) => {
                Self::trip(guard);
                Err(timed_out_error(budget))
            }
        }
    }

    /// Open the breaker and put a background prober in charge of closing
    /// it, so the command that re-tests Redis is never a business one.
    ///
    /// Without a registered connection there is nothing to probe with —
    /// the only way in is a failure during [`connect_with`] itself, before
    /// any connection exists — and the breaker falls back to admitting one
    /// caller once the window expires, or it would never close at all.
    fn trip(guard: &Arc<Self>) {
        guard.breaker.open();
        let Some(conn) = lock(&guard.prober).clone() else {
            return;
        };
        let Some(claim) = guard.breaker.claim_prober() else {
            return;
        };
        let guard = Arc::clone(guard);
        tokio::spawn(async move { probe_until_closed(guard, conn, claim).await });
    }
}

/// Re-test Redis once per window until the breaker closes. Runs detached,
/// off the request path; exactly one of these exists per open breaker
/// ([`Breaker::claim_prober`]).
async fn probe_until_closed(guard: Arc<Guard>, conn: ConnKind, claim: u64) {
    // What one probe can cost at worst. Not the command budget for a
    // sentinel, where a probe may re-walk the sentinels to re-resolve the
    // master first — and `timeout_secs` has no upper bound, so a deadline
    // sized on a constant would expire under a live prober on some
    // configurations and let callers pay the budget after all.
    let probe_budget = match &conn {
        ConnKind::Sentinel(pool) => pool.discovery_timeout + guard.timeout,
        _ => guard.timeout,
    };
    loop {
        if !guard
            .breaker
            .hold_off(claim, guard.breaker.window + probe_budget)
        {
            return;
        }
        tokio::time::sleep(guard.breaker.window).await;
        let seen = guard.breaker.generation();
        match probe_ping(&conn, guard.timeout).await {
            Ok(()) => {
                if guard.breaker.close_from_prober(claim, seen) {
                    tracing::info!(
                        target: "aibp::redis",
                        "redis answered the cool-off probe; commands resume"
                    );
                    return;
                }
                // A command that was already in flight when the outage
                // began landed its failure while this probe ran. Its
                // evidence is newer than this probe's — keep probing.
            }
            Err(e) => {
                tracing::debug!(
                    target: "aibp::redis",
                    error = %e,
                    window_secs = guard.breaker.window.as_secs(),
                    "redis cool-off probe failed; commands keep short-circuiting"
                );
            }
        }
    }
}

/// One PING for the prober. Deliberately outside [`Guard::run`]: the
/// breaker is open, so the guard would short-circuit the very command
/// that is meant to reach the network.
async fn probe_ping(kind: &ConnKind, budget: Duration) -> RedisResult<()> {
    async fn ping<C: ConnectionLike + Send>(conn: &mut C, budget: Duration) -> RedisResult<()> {
        match tokio::time::timeout(budget, redis::cmd("PING").query_async(conn)).await {
            Ok(r) => r,
            Err(_) => Err(timed_out_error(budget)),
        }
    }

    match kind {
        ConnKind::Single(c) => ping(&mut c.clone(), budget).await,
        ConnKind::Cluster(c) => ping(&mut c.clone(), budget).await,
        ConnKind::Sentinel(pool) => {
            let cached = pool.cached.lock().await.clone();
            let mut conn = match cached {
                Some(conn) => conn,
                None => {
                    let mut client = pool.client.lock().await;
                    match tokio::time::timeout(
                        pool.discovery_timeout,
                        client.get_async_connection_with_config(&conn_config(budget)),
                    )
                    .await
                    {
                        Ok(conn) => conn?,
                        Err(_) => return Err(timed_out_error(pool.discovery_timeout)),
                    }
                }
            };
            let answered = ping(&mut conn, budget).await;
            // A failed probe drops the cached master so the next one
            // re-resolves it: an outage that was really a failover leaves
            // this connection pointing at a demoted node.
            *pool.cached.lock().await = answered.is_ok().then_some(conn);
            answered
        }
    }
}

/// Nothing under these locks can panic, so they cannot be poisoned;
/// taking the value through a poisoned guard would be equally correct if
/// one ever were.
fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A fixed-window cool-off. Open until `open_until` has passed, then the
/// next command probes Redis for real.
///
/// `generation` counts openings, so a success can tell "the breaker I saw
/// closed when I started" from "a breaker something else opened while I
/// was in flight". A plain timestamp comparison cannot: the two events
/// are microseconds apart.
struct Breaker {
    window: Duration,
    state: std::sync::Mutex<BreakerState>,
}

#[derive(Default)]
struct BreakerState {
    open_until: Option<Instant>,
    generation: u64,
    /// The prober in charge of closing this breaker, if any. An id rather
    /// than a flag, because the claim can change hands: a prober whose
    /// deadline lapsed has it taken back by the caller that got through,
    /// and the failure of THAT caller starts a replacement. The original
    /// must not then renew the replacement's window or close the breaker
    /// on evidence the replacement never asked for — with a flag, both
    /// would read as "a prober is in charge" and both probers would run
    /// on one connection.
    prober: Option<u64>,
    /// Ids handed out so far, so a returning prober cannot match a
    /// claim it no longer owns.
    claims: u64,
}

impl Breaker {
    fn new(window: Duration) -> Self {
        Self {
            window,
            state: std::sync::Mutex::new(BreakerState::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BreakerState> {
        lock(&self.state)
    }

    /// True once something has closed the breaker on evidence, rather
    /// than its window merely having expired with nothing to show for it.
    #[cfg(test)]
    fn is_closed(&self) -> bool {
        self.lock().open_until.is_none()
    }

    /// Whether a caller arriving now is held off. ONE predicate, read by
    /// both the pre-flight check on [`RedisConn::acquire`] and by
    /// [`Breaker::admit`] — a caller the pre-flight check turns away
    /// never reaches `admit`, so anything `admit` alone knew (a grace
    /// period, a fallback) would never be reached on the request path at
    /// all, and the breaker could latch open for the life of the process.
    ///
    /// A live prober is expressed as a deadline in the future rather than
    /// as a flag, precisely so it needs no second predicate: it claims
    /// the sleep AND the probe that follows before each round
    /// ([`Breaker::hold_off`]), and one that stopped without closing the
    /// breaker simply lets its deadline pass.
    fn is_open(&self) -> bool {
        let st = self.lock();
        st.open_until.is_some_and(|until| Instant::now() < until)
    }

    /// Decide whether this command reaches Redis, and hand back the
    /// generation it is allowed to close.
    ///
    /// `None` short-circuits. While a prober is in charge that is every
    /// caller, until the prober itself closes the breaker — the point of
    /// the prober being that a re-test against an unreachable Redis costs
    /// the full command budget, and no business request should pay it.
    ///
    /// The last arm is the no-prober fallback ([`Guard::trip`]): one
    /// caller is admitted once the window expires and the window is
    /// re-armed behind it, so commands arriving while that probe is in
    /// flight still short-circuit instead of all paying the budget.
    fn admit(&self) -> Option<u64> {
        let mut st = self.lock();
        match st.open_until {
            None => Some(st.generation),
            Some(until) if Instant::now() < until => None,
            // The deadline has passed: either no prober was ever
            // registered (a failure during `connect_with` itself), or the
            // one that claimed it stopped without closing the breaker —
            // its task was dropped, or the runtime is gone. Either way,
            // admit one caller and re-arm behind it, which is what the
            // window alone used to do; releasing the claim also lets the
            // next failure start a fresh prober.
            Some(_) => {
                st.prober = None;
                st.open_until = Some(Instant::now() + self.window);
                Some(st.generation)
            }
        }
    }

    fn open(&self) {
        let mut st = self.lock();
        st.open_until = Some(Instant::now() + self.window);
        st.generation = st.generation.wrapping_add(1);
    }

    /// Take charge of probing, if nothing else already has. True means the
    /// caller must start the prober task; it stays true until that task
    /// closes the breaker.
    fn claim_prober(&self) -> Option<u64> {
        let mut st = self.lock();
        if st.prober.is_some() {
            return None;
        }
        st.claims += 1;
        st.prober = Some(st.claims);
        st.prober
    }

    fn generation(&self) -> u64 {
        self.lock().generation
    }

    /// The prober claiming the next `for_` of short-circuiting: its wait
    /// plus the probe that follows, so nothing can read it as stopped
    /// while it is working. False means the claim is no longer this
    /// prober's — a caller took it back after the deadline passed, or the
    /// breaker closed — and the task must end rather than probe on;
    /// otherwise a second prober started meanwhile would double up, and
    /// the two would serialize on the same connection.
    fn hold_off(&self, claim: u64, for_: Duration) -> bool {
        let mut st = self.lock();
        if st.prober != Some(claim) {
            return false;
        }
        st.open_until = Some(Instant::now() + for_);
        true
    }

    /// Close the breaker on the prober's evidence and release the
    /// prober's claim. False when a failure newer than `seen` re-opened
    /// it, which leaves the claim in place — the prober keeps going.
    fn close_from_prober(&self, claim: u64, seen: u64) -> bool {
        let mut st = self.lock();
        if st.prober != Some(claim) || st.generation != seen {
            return false;
        }
        st.open_until = None;
        st.prober = None;
