//! Connection-layer settings and error rendering for upstream HTTP calls.
//!
//! Every provider bridge talks to its upstream through a `reqwest::Client`.
//! Two things live here because they must be identical across all of them:
//!
//! - [`client_builder`] — a `ClientBuilder` pre-loaded with the process-wide
//!   connection settings ([`UpstreamHttpConfig`]). reqwest's own defaults
//!   leave TCP keepalive off, impose no connect timeout, and keep idle
//!   pooled connections for 90s — longer than the idle timeout of a typical
//!   LB/NAT/proxy hop in front of a provider, so a pooled connection can be
//!   reaped upstream and still be handed out here, failing the next request.
//! - [`transport_error_message`] — renders a `reqwest::Error` with its full
//!   `source()` chain. The top-level `Display` is only ever
//!   "error sending request for url (…)", which is the same string for a DNS
//!   failure, a TCP reset, a TLS handshake error, and a stale pooled
//!   connection. The chain is what tells them apart.

use std::sync::OnceLock;
use std::time::Duration;

use crate::bridge::BridgeError;
use crate::upstream_tls::TlsSettings;

/// Suffixes marking a query parameter whose value is a credential and must
/// be redacted out of logged URLs. Vertex/Gemini accept `?key=` and
/// `?access_token=`, and an operator can put either directly in a
/// ProviderKey `api_base`, so a URL echoed into a log line can carry live
/// credentials.
///
/// Matched as a **suffix** of the parameter name after lowercasing and
/// stripping `-`/`_`, which covers the vendor-prefixed and punctuation
/// variants without enumerating them: `api-key` / `api_key` / `apiKey` all
/// end in `key`; `client_secret` in `secret`; SigV4's `X-Amz-Signature`,
/// `X-Amz-Security-Token`, and `X-Amz-Credential` in `signature`, `token`,
/// and `credential`. Over-redacting an unrelated parameter costs a little
/// diagnostic detail; under-redacting leaks a live key into a log store.
const SENSITIVE_PARAM_SUFFIXES: &[&str] = &[
    "key",
    "token",
    "secret",
    "password",
    "credential",
    "sig",
    "signature",
];

/// Whether a query parameter's value is credential material.
fn is_sensitive_param(name: &str) -> bool {
    let normalized: String = name
        .chars()
        .filter(|c| *c != '-' && *c != '_')
        .flat_map(|c| c.to_lowercase())
        .collect();
    SENSITIVE_PARAM_SUFFIXES
        .iter()
        .any(|s| normalized.ends_with(s))
}

/// Cap on how many `source()` links are walked. Real reqwest/hyper chains
/// are 3-5 deep; the bound just keeps a pathological cycle from running away.
const MAX_SOURCE_DEPTH: usize = 8;

/// Connection-layer settings shared by every upstream provider client.
///
/// Defaults follow the same reasoning LiteLLM applies to its own upstream
/// pool: bound the connect phase, keep the kernel probing so a NAT/LB hop
/// can't silently reap a connection while a slow model is still thinking,
/// and expire pooled connections well before a typical upstream idle
/// timeout would.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamHttpConfig {
    /// Max time for DNS + TCP + TLS before the attempt fails. Without it a
    /// black-holed upstream is only bounded by the model's overall timeout.
    /// The Realtime dial — the one outbound stack with no deadline of its
    /// own — spends it on the WebSocket handshake exchange too.
    pub connect_timeout: Option<Duration>,
    /// Idle time before the kernel sends the first TCP keepalive probe.
    /// Keeps a long wait for a slow first token from being reaped by a NAT
    /// or LB idle timer.
    pub tcp_keepalive: Option<Duration>,
    /// Interval between subsequent keepalive probes.
    pub tcp_keepalive_interval: Option<Duration>,
    /// Unacknowledged probes before the kernel drops the connection.
    pub tcp_keepalive_retries: Option<u32>,
    /// How long an idle connection may sit in the pool before it is
    /// discarded. Must stay below the shortest idle timeout on the path to
    /// the provider, or the pool will hand out connections the far end has
    /// already closed.
    pub pool_idle_timeout: Option<Duration>,
    /// Cap on idle connections kept per upstream host. `None` leaves
    /// reqwest's default (unbounded).
    pub pool_max_idle_per_host: Option<usize>,
    /// Trust material for the TLS handshake — see [`TlsSettings`]. Lives
    /// here rather than beside each client so the private-CA / mTLS /
    /// verification decision is made once and reaches every outbound
    /// stack, not just the ones someone remembered to wire.
    pub tls: TlsSettings,
}

impl Default for UpstreamHttpConfig {
    fn default() -> Self {
        Self {
            connect_timeout: Some(Duration::from_secs(5)),
            tcp_keepalive: Some(Duration::from_secs(60)),
            tcp_keepalive_interval: Some(Duration::from_secs(30)),
            tcp_keepalive_retries: Some(5),
            pool_idle_timeout: Some(Duration::from_secs(30)),
            pool_max_idle_per_host: None,
            tls: TlsSettings::default(),
        }
    }
}

static CONFIG: OnceLock<UpstreamHttpConfig> = OnceLock::new();

/// Install the process-wide upstream connection settings. Called once
/// during boot, before any bridge builds its client. Later calls are
/// ignored — the pools are already built, so a second set would silently
/// not apply.
///
/// Fails when the configured TLS material does not parse, which is the
/// point at which a wrong `upstream.tls.ca_file` should stop the boot
/// rather than become a transport error on the first upstream call.
pub fn init(cfg: UpstreamHttpConfig) -> Result<(), String> {
    crate::upstream_tls::init_reqwest_material(&cfg.tls)?;
    let _ = CONFIG.set(cfg);
    Ok(())
}

/// The active settings, defaulting when [`init`] was never called (tests,
/// embedded uses).
pub fn config() -> &'static UpstreamHttpConfig {
    CONFIG.get_or_init(UpstreamHttpConfig::default)
}

/// A `reqwest::ClientBuilder` with the connection settings, deployment's
/// outbound TLS trust, and versioned `aibp` user agent applied.
pub fn client_builder() -> reqwest::ClientBuilder {
    let b = base_client_builder();
    apply_tls(b, &config().tls)
}

/// [`client_builder`] for a peer the caller, not the operator, chose (a
/// media URL): the same connection settings and certificate verification
/// (`upstream.tls.ca_file` and `verify`), but never the upstream mTLS
/// client identity, which only upstreams may be shown.
pub fn caller_chosen_peer_client_builder() -> reqwest::ClientBuilder {
    let mut b = base_client_builder();
    for root in &crate::upstream_tls::reqwest_material().roots {
        b = b.add_root_certificate(root.clone());
    }
    if !config().tls.verify {
        b = b.danger_accept_invalid_certs(true);
    }
    b
}

fn base_client_builder() -> reqwest::ClientBuilder {
    let cfg = config();
    let mut b = reqwest::Client::builder()
        .user_agent(format!("aibp/{}", &*aibp_core::BUILD_VERSION))
        // Every client in the process resolves through the one cache, so
        // a burst of new connections to a host costs one lookup however
        // many clients it is spread over — including the per-ProviderKey
        // and per-guardrail ones rebuilt on each configuration snapshot.
        // Per-name overrides (`resolve_to_addrs`, the private-link
        // address pin) still apply on top and never reach it.
        .dns_resolver(crate::dns_cache::shared())
        .pool_idle_timeout(cfg.pool_idle_timeout)
        .tcp_keepalive(cfg.tcp_keepalive);
    if let Some(d) = cfg.connect_timeout {
        b = b.connect_timeout(d);
    }
    if let Some(d) = cfg.tcp_keepalive_interval {
        b = b.tcp_keepalive_interval(d);
    }
    if let Some(n) = cfg.tcp_keepalive_retries {
        b = b.tcp_keepalive_retries(n);
    }
    if let Some(n) = cfg.pool_max_idle_per_host {
        b = b.pool_max_idle_per_host(n);
    }
    b
}

/// Layer the outbound trust decision onto a builder. Split out so the
/// per-ProviderKey clients get byte-for-byte the same treatment as the
/// shared one.
pub(crate) fn apply_tls(
    mut b: reqwest::ClientBuilder,
    tls: &TlsSettings,
) -> reqwest::ClientBuilder {
    let material = crate::upstream_tls::reqwest_material();
    for root in &material.roots {
        b = b.add_root_certificate(root.clone());
    }
    if let Some(identity) = &material.identity {
        b = b.identity(identity.clone());
    }
    if !tls.verify {
        b = b.danger_accept_invalid_certs(true);
    }
    b
}

/// Render a `reqwest::Error` as a single diagnostic line: the top-level
/// message followed by every distinct `source()` cause, with credentials
/// stripped from any embedded URL.
///
/// reqwest's own `Display` stops at "error sending request for url (…)",
/// which is identical for a DNS failure, a refused connection, a TLS
/// handshake error, and a pooled connection the far end already closed.
/// The causes below it are what name the actual fault, e.g.
