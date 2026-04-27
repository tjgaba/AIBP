//! Real [`ConfigProvider`] backed by `etcd-client`.
//!
//! Connection sequence (spec §2):
//! - The initial connect splits its failures by cause: an etcd that never
//!   answered leaves the connection pending for the supervisor's retry
//!   loop, while credentials etcd refused are returned to the caller. The
//!   fixed-interval 5s × 5 ladder is now only the `export` CLI's
//!   ([`EtcdConfigProvider::connect_with_policy`])
//! - On success, `get` with prefix to bootstrap
//! - `watch` with `start_revision = range_revision + 1` to avoid a gap
//! - Compaction errors map to [`ProviderError::Compacted`] so the
//!   supervisor can trigger a full resync

use async_trait::async_trait;
use etcd_client::{ConnectOptions, EventType, GetOptions, WatchOptions};
use futures::{Stream, StreamExt};
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use crate::client::{
    classify, format_etcd_error, kv_client, watch_client, CallError, ConnectError, LazyEtcdClient,
};
use crate::provider::{ConfigProvider, ProviderError, RawEntry, WatchEvent};

/// Fixed-interval retry: 5s × 5 attempts (spec §2).
pub const CONNECT_RETRY_INTERVAL: Duration = Duration::from_secs(5);
pub const CONNECT_MAX_ATTEMPTS: u32 = 5;

/// Retry policy used on the initial connect. Exposed for tests so they
/// can shrink the interval; production uses [`ConnectPolicy::default`].
#[derive(Debug, Clone, Copy)]
pub struct ConnectPolicy {
    pub interval: Duration,
    pub attempts: u32,
}

impl Default for ConnectPolicy {
    fn default() -> Self {
        Self {
            interval: CONNECT_RETRY_INTERVAL,
            attempts: CONNECT_MAX_ATTEMPTS,
        }
    }
}

pub struct EtcdConfigProvider {
    /// The connection, which may not have been established yet: an etcd
    /// that could not be reached at boot is dialled again by whichever
    /// call the supervisor's retry loop makes next. Sub-clients are taken
    /// from it per call — they are `Clone`-cheap (internally Arc'd) and
    /// carry the raised decode limit, which `Client::get` /
    /// `Client::watch` would not.
    client: Arc<LazyEtcdClient>,
    prefix: String,
    /// Bound applied to each request/response call this provider makes —
    /// the range read in [`Self::load_all`] and the watch-create
    /// handshake in [`Self::watch`]. `None` leaves them unbounded, and
    /// the established watch stream is never bounded by it.
    ///
    /// Applied per call with [`tokio::time::timeout`] rather than through
    /// `ConnectOptions::with_timeout`, for two reasons. That option is
    /// channel-wide, so it would also bound consuming the watch. And it
    /// bounds only the response *future*: tonic's `GrpcTimeout` races the
    /// deadline against the arrival of response headers and then lets the
    /// body stream run untimed, so an etcd that answers a range request
    /// and stalls part-way through a large body would still hang here
    /// forever — the very case a bound on the configuration read is for.
    /// Wrapping the call bounds it whole, body included.
    request_timeout: Option<Duration>,
}

impl std::fmt::Debug for EtcdConfigProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EtcdConfigProvider")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

impl EtcdConfigProvider {
    /// Connect for a gateway boot, splitting the failure by cause.
    ///
    /// A dial that etcd never answered is not an error here: the provider
    /// comes back with its connection still pending and the watch
    /// supervisor's retry loop dials again, which is what an
    /// unauthenticated deployment has always done (`Client::connect` does
    /// no I/O without credentials, so every failure lands on the first
    /// read). The gateway boots, holds the proxy listener closed and binds
    /// as soon as a configuration arrives.
    ///
    /// Credentials etcd has refused are fatal and returned as
    /// [`ProviderError::Rejected`] on the first answer — no retry ladder,
    /// because no amount of waiting turns a wrong password into a right
    /// one, and a boot that hangs on one is worse than a boot that stops
    /// and says so.
    pub async fn connect(
        endpoints: &[String],
        prefix: impl Into<String>,
        options: Option<ConnectOptions>,
        request_timeout: Option<Duration>,
        dial_timeout: Option<Duration>,
    ) -> Result<Self, ProviderError> {
        let prefix = prefix.into();
        let client = Arc::new(LazyEtcdClient::new(
            endpoints.to_vec(),
            options,
            dial_timeout,
        ));
        match client.connect_now().await {
            Ok(()) => tracing::info!(prefix = %prefix, "etcd connected"),
            // A token etcd will not accept is grouped with an etcd that
            // did not answer, not with a refused credential: nothing
            // about the configured user is in question, and the next
            // call dials again and authenticates again.
            Err(err @ (ConnectError::Unreachable(_) | ConnectError::Unauthenticated(_))) => {
                tracing::warn!(
                    error = %err.detail(),
                    prefix = %prefix,
                    "etcd is not reachable yet — starting anyway and retrying in the background; \
                     the proxy listener stays closed until a configuration is applied",
                )
            }
            Err(err @ ConnectError::Rejected(_)) => {
                return Err(ProviderError::Rejected(err.detail().to_string()))
            }
        }
        Ok(Self {
            client,
            prefix,
            request_timeout,
        })
    }

    /// Connect eagerly, retrying an unreachable etcd on `policy` and
    /// failing once it is exhausted. For callers that cannot wait for a
    /// source to come back — the `export` CLI — rather than the gateway,
    /// which uses [`Self::connect`] and defers to the supervisor.
    ///
    /// Refused credentials end it on the first answer, as they do there.
    pub async fn connect_with_policy(
        endpoints: &[String],
        prefix: impl Into<String>,
        options: Option<ConnectOptions>,
        request_timeout: Option<Duration>,
        dial_timeout: Option<Duration>,
        policy: ConnectPolicy,
    ) -> Result<Self, ProviderError> {
        let prefix = prefix.into();
        let client = Arc::new(LazyEtcdClient::new(
            endpoints.to_vec(),
            options,
            dial_timeout,
        ));
        let mut last_err: Option<String> = None;
        for attempt in 1..=policy.attempts {
            match client.connect_now().await {
                Ok(()) => {
                    tracing::info!(attempt, prefix = %prefix, "etcd connected");
                    return Ok(Self {
                        client,
                        prefix,
                        request_timeout,
                    });
                }
                Err(err @ ConnectError::Rejected(_)) => {
                    return Err(ProviderError::Rejected(err.detail().to_string()))
                }
                Err(err @ (ConnectError::Unreachable(_) | ConnectError::Unauthenticated(_))) => {
                    let detail = err.detail().to_string();
                    tracing::warn!(
                        attempt,
                        max = policy.attempts,
                        error = %detail,
                        "etcd connect failed — retrying",
                    );
                    last_err = Some(detail);
                    if attempt < policy.attempts {
                        tokio::time::sleep(policy.interval).await;
                    }
                }
            }
        }
        Err(ProviderError::Connect(
            last_err.unwrap_or_else(|| "exhausted retries".to_string()),
        ))
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }
}

impl From<ConnectError> for ProviderError {
    /// Every class reaches the supervisor, which backs off and retries
    /// whichever it gets — the split is what the boot path acts on, and
    /// what the operator reads in the warn line.
    fn from(err: ConnectError) -> Self {
        match &err {
            ConnectError::Unreachable(detail) => ProviderError::Connect(detail.clone()),
            ConnectError::Rejected(detail) => ProviderError::Rejected(detail.clone()),
            // Only the DIAL reaches here with this — a call's has been
            // re-authenticated and retried first (see `provider_error`).
            // A dial refused with `Unauthenticated` has nothing to
            // re-authenticate: it just tried. Retryable rather than
            // fatal, because a cluster whose authentication was being
            // re-enabled as the gateway dialled answers exactly this and
            // then starts working.
            ConnectError::Unauthenticated(detail) => ProviderError::Connect(detail.clone()),
        }
    }
}

/// Report one failed etcd call.
///
/// `into_err` names the call — the range read, the watch create — so the
/// supervisor's warn line attributes the failure to the right step. It is
/// attribution, not control flow: `Supervisor::run` routes every
/// `ProviderError` out of a cycle to the same reconnect-with-backoff
/// path, so the aborted call is retried whichever variant carries it.
///
/// A refusal is reported as such wherever etcd hands it over, not only on
/// the dial: a user who authenticates but lacks the permission is refused
/// by the range read. That never heals by retrying, and reporting it as
/// ordinary transport trouble is what buries it in a warn line that
/// repeats forever.
fn provider_error(
    err: CallError,
    what: &str,
    into_err: fn(String) -> ProviderError,
) -> ProviderError {
    match err {
        CallError::Connect(err) => err.into(),
        CallError::ConnectTimeout(d) => ProviderError::Connect(format!(
            "etcd connect exceeded etcd.request_timeout_ms ({} ms)",
            d.as_millis()
        )),
        CallError::CallTimeout(d) => into_err(format!(
            "{what} exceeded etcd.request_timeout_ms ({} ms)",
            d.as_millis()
        )),
        CallError::Call(err) => match classify(&err) {
            ConnectError::Rejected(detail) => ProviderError::Rejected(detail),
            // Already retried on a freshly authenticated connection and
            // refused again, so it does not belong on the routine warn
            // path — but it does not belong under "your credentials are
            // wrong" either, since etcd just accepted them. Its own
            // variant, and its own line.
            ConnectError::Unauthenticated(detail) => ProviderError::TokenRefused(detail),
            ConnectError::Unreachable(_) => into_err(format_etcd_error(&err)),
        },
    }
}

#[async_trait]
impl ConfigProvider for EtcdConfigProvider {
    async fn load_all(&self) -> Result<(Vec<RawEntry>, i64), ProviderError> {
        // Through `LazyEtcdClient::call`, so the read is bounded, and so
        // a token etcd has forgotten — it restarted, or the token's TTL
        // elapsed — is re-authenticated and retried here instead of
        // failing every cycle until the gateway is restarted.
        //
        // The dial it may have to make first is bounded like the call it
        // is part of. Without credentials there is nothing to dial here —
        // the channel connects inside the `get`, under the same bound —
        // but with them the `Authenticate` round trip happens on the way
        // in, and an endpoint that accepts TCP and answers nothing would
        // otherwise hold this read open forever: no backoff, no failure
        // recorded, and `/status/config` still reporting connected.
        let prefix = self.prefix.as_bytes().to_vec();
        let resp = self
            .client
            .call(self.request_timeout, move |client| {
                let prefix = prefix.clone();
