//! Downstream client attribution for usage logs (#492).
//!
//! Resolves the real client IP and the `User-Agent` once per request and
//! exposes them via the [`ClientContext`] extractor — the same low-churn
//! `FromRequestParts` pattern handlers already use for `AuthenticatedKey`.
//!
//! IP resolution mirrors nginx `set_real_ip_from` + `real_ip_recursive`:
//! the immediate TCP peer is the client unless it's a configured trusted
//! proxy, in which case the configured forwarded header (default
//! `x-forwarded-for`) is walked to find the originating address. With no
//! trusted proxies configured (the default) the peer is always logged.

use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use aibp_core::config::RealIpConfig;
use axum::extract::{ConnectInfo, FromRef, FromRequestParts};
use axum::http::request::Parts;
use axum::http::HeaderMap;
use ipnet::IpNet;

use crate::state::ProxyState;

/// Pre-parsed `proxy.real_ip` config carried on [`ProxyState`] so the
/// per-request extractor doesn't re-parse CIDRs on the hot path.
#[derive(Debug, Clone, Default)]
pub struct ResolvedRealIp {
    pub trusted: Vec<IpNet>,
    pub recursive: bool,
    pub header: String,
}

impl ResolvedRealIp {
    /// Build from validated config. CIDRs are already validated at config
    /// load (`Config::validate`); a malformed entry here degrades to
    /// "trust nothing" rather than panicking on the request path.
    pub fn from_config(cfg: &RealIpConfig) -> Self {
        Self {
            trusted: cfg.parse_trusted().unwrap_or_default(),
            recursive: cfg.recursive,
            header: cfg.header.clone(),
        }
    }
}

/// nginx `set_real_ip_from` + `real_ip_recursive` equivalent.
///
/// - `peer`      – TCP peer address (from `ConnectInfo`).
/// - `forwarded` – parsed forwarded-header list, left-to-right as received.
/// - `trusted`   – pre-parsed trusted-proxy CIDRs.
/// - `recursive` – nginx `real_ip_recursive` on/off.
pub fn resolve_client_ip(
    peer: IpAddr,
    forwarded: &[IpAddr],
    trusted: &[IpNet],
    recursive: bool,
) -> IpAddr {
    // An IPv4 address written in its IPv4-mapped IPv6 form is the same
    // address, and an IPv4 CIDR has to match it.
    let is_trusted = |ip: &IpAddr| trusted.iter().any(|n| n.contains(&ip.to_canonical()));
    // nginx only rewrites $remote_addr when the connection itself comes
    // from a trusted proxy. An untrusted peer IS the client.
    if !is_trusted(&peer) {
        return peer;
    }
    if recursive {
        // Walk right-to-left; the first untrusted address is the client.
        for ip in forwarded.iter().rev() {
            if !is_trusted(ip) {
                return *ip;
            }
        }
        // Every forwarded entry trusted (or list empty): leftmost, else peer.
        forwarded.first().copied().unwrap_or(peer)
    } else {
        // Non-recursive: the rightmost forwarded entry (the address
        // immediately upstream of the trusted peer). Empty list → peer.
        forwarded.last().copied().unwrap_or(peer)
    }
}

/// Parse the configured forwarded header into a left-to-right IP list.
/// Concatenates every header field instance (a client may send several)
/// in received order, splits each on `,`, trims whitespace, strips an
/// optional `:port` (or `[v6]:port`) suffix, and skips tokens that don't
/// parse as an IP. Using `get_all` (not `get`) so a spoofed extra
/// `x-forwarded-for` field can't hide entries from the trusted-proxy walk.
fn parse_forwarded(headers: &axum::http::HeaderMap, header: &str) -> Vec<IpAddr> {
    headers
        .get_all(header)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|raw| raw.split(','))
        .filter_map(|tok| parse_forwarded_token(tok.trim()))
        .collect()
}

fn parse_forwarded_token(tok: &str) -> Option<IpAddr> {
    if tok.is_empty() {
        return None;
    }
    // Bracketed IPv6, optionally with a port: `[::1]` or `[::1]:443`.
    if let Some(rest) = tok.strip_prefix('[') {
        let inner = rest.split(']').next().unwrap_or("");
        return inner.parse().ok();
    }
    // Bare address first; fall back to stripping a single `:port` (IPv4
