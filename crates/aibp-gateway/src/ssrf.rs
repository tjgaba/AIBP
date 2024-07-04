//! `outbound.ssrf_protection`: whether a request to a URL an API caller
//! supplied may reach a given address.
//!
//! On, every address the request connects to must be publicly routable.
//! A direct connection resolves the name here, checks every address in
//! the answer, and connects to exactly those addresses — never to a
//! second lookup that a rebinding name could answer differently; that
//! holds for `http` and `https` alike because the check lives in the
//! client's resolver, while the host name still rides `Host` and SNI.
//! When an environment proxy applies to the URL, the name is resolved and
//! checked here first and the proxy then resolves it again itself, which
//! cannot be pinned. `allowed_hosts` is the only way past the check, and
//! `enabled: false` removes it.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, OnceLock};

use hyper_util::client::proxy::matcher::Matcher;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::Url;

/// `outbound.ssrf_protection`, parsed once at boot.
#[derive(Clone)]
pub struct SsrfProtection {
    enabled: bool,
    allowed_hosts: Vec<AllowedHost>,
    /// Which URLs an environment proxy takes: the matcher the HTTP clients
    /// themselves use, read from the same environment.
    proxies: Arc<Matcher>,
}

impl std::fmt::Debug for SsrfProtection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SsrfProtection")
            .field("enabled", &self.enabled)
            .field("allowed_hosts", &self.allowed_hosts)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AllowedHost {
    host: String,
    port: Option<u16>,
}

impl SsrfProtection {
    pub fn from_config(cfg: &aibp_core::config::SsrfProtectionConfig) -> Result<Self, String> {
        let allowed_hosts = cfg
            .allowed_hosts
            .iter()
            .map(|entry| {
                parse_allowed_host(entry).ok_or_else(|| {
                    format!(
                        "outbound.ssrf_protection.allowed_hosts: {entry:?} is not a host or \
                         host:port (write an IPv6 address with a port as [addr]:port)"
                    )
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            enabled: cfg.enabled,
            allowed_hosts,
            proxies: Arc::new(Matcher::from_system()),
        })
    }

    /// As if no proxy were configured, whatever the environment says.
    #[cfg(test)]
    pub(crate) fn without_proxies(mut self) -> Self {
        self.proxies = Arc::new(Matcher::builder().build());
        self
    }

    fn proxied(&self, url: &Url) -> bool {
        url.as_str()
            .parse::<http::Uri>()
            .is_ok_and(|uri| self.proxies.intercept(&uri).is_some())
    }

    fn allows(&self, host: &str, port: u16) -> bool {
        self.allowed_hosts
            .iter()
            .any(|a| a.host == host && a.port.is_none_or(|p| p == port))
    }

    /// How a request to `url` is sent, or why it may not be. Async because
    /// a URL an environment proxy takes is resolved and checked here.
    pub async fn route(&self, url: &Url) -> Result<Route, Refusal> {
        let (host, ip) = host_of(url).ok_or(Refusal::BadUrl)?;
        let port = url.port_or_known_default().ok_or(Refusal::BadUrl)?;
        let proxied = self.proxied(url);
        let unchecked = if proxied {
            Route::Proxied
        } else {
            Route::Direct
        };
        if !self.enabled || self.allows(&host, port) {
            return Ok(unchecked);
        }
        // The resolver never sees an address literal, so it is checked here.
        if let Some(ip) = ip {
            return if is_public(ip) {
                Ok(unchecked)
            } else {
                Err(Refusal::Blocked(ip))
            };
        }
        if !proxied {
            return Ok(Route::Pinned);
        }
        check_all(resolve(&host).await?)?;
        Ok(Route::Proxied)
    }
}

/// `url`'s host as an `allowed_hosts` entry spells it, and the address
/// when the host is an address literal.
fn host_of(url: &Url) -> Option<(String, Option<IpAddr>)> {
    Some(match url.host()? {
        url::Host::Domain(d) => (d.trim_end_matches('.').to_ascii_lowercase(), None),
        url::Host::Ipv4(a) => (a.to_string(), Some(IpAddr::V4(a))),
        url::Host::Ipv6(a) => (a.to_string(), Some(IpAddr::V6(a))),
    })
}

/// The client a permitted request goes out on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// Direct, through the resolver that refuses non-public addresses.
    Pinned,
