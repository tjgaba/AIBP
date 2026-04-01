//! Surviving an etcd auth token the server no longer accepts.
//!
//! `etcd-client` authenticates once, inside `Client::connect`, and never
//! again. The token it gets there is the only one that connection will
//! ever carry, and etcd stops accepting it in two ordinary situations:
//!
//! 1. **The token's TTL elapses.** Answered `Unauthenticated`
//!    (`etcdserver: invalid auth token`).
//! 2. **The auth store's revision changes** — someone runs `etcdctl user
//!    add`, grants a role, edits a permission. Every token issued before
//!    that is refused from the moment it lands, and answered
//!    `InvalidArgument` (`etcdserver: revision of auth store is old`),
//!    sharing a status code with a wrong password.
//!
//! Every later call is then refused, and before this the only cure was
//! restarting the gateway. Note what is *not* on the list: an etcd
//! restart on its own does not invalidate anything, because
//! `Authenticate` is a raft entry and replaying the WAL re-registers the
//! tokens it minted.
//!
//! Both need a server that really issues and forgets tokens — the status
//! code, the wording and the *timing* are etcd's, not something a stub
//! can stand in for. Bracketed by `ETCD_AUTH_TTL_TEST_URL` (the pattern
//! `auth_connect_integration.rs` uses): the tests no-op when it is unset,
//! so a local `cargo test` without docker still passes. CI starts the
//! cluster and sets the variables in `.github/workflows/ci.yml`.
//!
//! The cluster this file uses is a **third** etcd, separate from the
//! `ETCD_AUTH_TEST_URL` one, for two reasons. Its token lifetime is
//! seconds rather than the five-minute default, which would make every
//! other authenticated test depend on this feature. And it runs
//! `--auth-token jwt` rather than the default `simple`, which is what
//! reaches case 2 above: under `simple` the auth revision is read at
//! request time, so only JWT — what a multi-member cluster runs anyway —
//! refuses a token for it.
//!
//! The container and short-TTL cluster this needs were built by community
//! PR api7/aibp#763 (`okaybase`), which proposed the scheduled-refresh
//! fix these tests replace.

#![allow(clippy::expect_used)]

use std::sync::LazyLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aibp_etcd::{ConfigProvider, EtcdConfigProvider, ProviderError};
use etcd_client::ConnectOptions;

/// Two tests here change the cluster's auth store, which stales every
/// token every other test in this file is holding, so they take turns.
/// Test binaries are run one at a time, so nothing outside this file is
/// talking to it.
static ETCD: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

struct AuthEtcd {
    url: String,
    user: String,
    password: String,
    /// The lifetime of a token this cluster issues (the `ttl` inside its
    /// `--auth-token`). Read from the environment rather than assumed, so
    /// the sleep below tracks whatever CI started.
    token_ttl: Duration,
}

fn auth_ttl_etcd() -> Option<AuthEtcd> {
    Some(AuthEtcd {
        url: std::env::var("ETCD_AUTH_TTL_TEST_URL").ok()?,
        user: std::env::var("ETCD_AUTH_TTL_TEST_USER").ok()?,
        password: std::env::var("ETCD_AUTH_TTL_TEST_PASSWORD").ok()?,
        // Parsed strictly on purpose: a typo in the workflow would
        // otherwise turn every test in this file into a silent skip,
        // which on a check is the same colour as a pass.
        token_ttl: Duration::from_secs(
            std::env::var("ETCD_AUTH_TTL_TEST_SECS")
                .ok()?
                .parse()
                .expect("ETCD_AUTH_TTL_TEST_SECS must be a whole number of seconds"),
        ),
    })
}

fn unique_suffix() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default()
}

fn unique_prefix() -> String {
    format!("/aibp-token-it-{}", unique_suffix())
}

impl AuthEtcd {
    fn credentials(&self) -> ConnectOptions {
        ConnectOptions::new().with_user(self.user.clone(), self.password.clone())
    }

    /// A client of this cluster that is not the one under test — used to
    /// seed the configuration the gateway then reads.
    async fn writer(&self) -> etcd_client::Client {
        etcd_client::Client::connect([self.url.clone()], Some(self.credentials()))
            .await
            .expect("seed client")
    }

    async fn provider(&self, prefix: &str) -> EtcdConfigProvider {
        EtcdConfigProvider::connect(
            std::slice::from_ref(&self.url),
            prefix,
            Some(self.credentials()),
            Some(Duration::from_secs(10)),
            Some(Duration::from_secs(10)),
        )
        .await
        .expect("the cluster is up and the credentials are good")
