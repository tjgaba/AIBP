//! One in-process answer per upstream hostname, shared by every outbound
//! client.
//!
//! Without it each new connection resolves its own name. That is invisible
//! in steady state, because a warm pool opens almost no connections, and
//! decisive when the pool is cold: a gateway resuming from a pause finds
//! every queued request without an idle connection, opens one per request,
//! and pays a `getaddrinfo` for each — 314 at once in the case this was
//! built for, each on its own blocking-pool thread, and under a cluster
//! resolver's `ndots:5` search list about ten DNS packets per lookup. The
//! answers were never lost; the stampede itself was the cost, on a core a
//! request worker also wanted.
//!
//! Two things fix that, and both are here: concurrent lookups of one name
//! collapse into one, and its answer is reused briefly afterwards.
//!
//! **The reuse window is wall-clock, not the record's own TTL.** The
//! platform resolver does not report a TTL — `getaddrinfo` has nowhere to
//! put one — so honouring it would mean resolving DNS ourselves instead of
//! asking the system, which would also take over the search list, the
//! hosts file and nsswitch. Mainstream gateways in this space cache the
//! same way, on a fixed window, for the same reason. [`ANSWER_TTL`] is
//! deliberately far shorter than theirs: a provider addressed through a
//! cluster Service changes address when its endpoints rotate, and a long
//! window means dialling a dead address until it expires.

use std::{
    collections::HashMap,
    net::{SocketAddr, ToSocketAddrs},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use tokio::sync::watch;

/// How long a successful answer is reused.
///
/// Short enough that an endpoint rotation behind a cluster Service costs
/// at most this much dialling of the old address, long enough that a
/// burst of connections to one host resolves once.
const ANSWER_TTL: Duration = Duration::from_secs(30);

/// How long a failure is reused. Long enough to collapse a burst that
/// arrives while a name is genuinely broken, short enough that a name
/// coming back is picked up promptly.
const FAILURE_TTL: Duration = Duration::from_secs(1);

/// Names remembered at once. Upstream hostnames come from configured
/// resources, so this is orders of magnitude above what a deployment
/// uses; it exists so a pathological configuration cannot grow the map
/// without bound.
const MAX_NAMES: usize = 1024;

type Answer = Result<Arc<Vec<SocketAddr>>, String>;

enum Entry {
    /// A lookup is running. Every later caller for this name waits for
    /// it instead of starting another.
    Running(watch::Receiver<Option<Answer>>),
    /// A finished lookup, reusable until `until`.
    Settled { answer: Answer, until: Instant },
}

/// The resolution cache itself, independent of any HTTP client crate.
///
/// Cloning shares the cache: every outbound client in the process holds
/// the same one, including the per-ProviderKey and per-guardrail clients
/// that are rebuilt whenever a configuration snapshot lands.
#[derive(Clone, Default)]
pub struct DnsCache {
    names: Arc<Mutex<HashMap<String, Entry>>>,
}

/// What [`DnsCache::claim`] found for a name.
enum Claim {
    /// A reusable answer.
    Ready(Answer),
    /// A lookup is running — this caller's or someone else's.
    Wait(watch::Receiver<Option<Answer>>),
}

impl DnsCache {
    /// The addresses for `host`, resolved at most once per name per
    /// window however many callers ask at once.
    pub async fn lookup(&self, host: &str) -> Result<Arc<Vec<SocketAddr>>, String> {
        let mut waiting = match self.claim(host) {
            Claim::Ready(answer) => return answer,
            Claim::Wait(waiting) => waiting,
        };
        loop {
            if let Some(answer) = waiting.borrow_and_update().clone() {
                return answer;
            }
            if waiting.changed().await.is_err() {
                // The lookup died without settling. Clear the name so the
                // next caller starts a new one instead of waiting on a
                // receiver nothing will ever send to.
                self.names.lock().expect("dns cache").remove(host);
                return Err(format!("resolving {host} did not finish"));
            }
        }
    }

    /// Take the answer for `host`, or the right to resolve it.
    fn claim(&self, host: &str) -> Claim {
        let now = Instant::now();
        let mut names = self.names.lock().expect("dns cache");
        match names.get(host) {
            Some(Entry::Settled { answer, until }) if *until > now => {
                return Claim::Ready(answer.clone())
            }
