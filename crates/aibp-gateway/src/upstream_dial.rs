//! A byte stream to an upstream for the outbound paths that do not ride
//! reqwest (the Realtime WebSocket), honouring the same proxy
//! environment as every reqwest upstream client.
//!
//! The proxy is chosen by the matcher reqwest itself uses: a `secure`
//! target reads `HTTPS_PROXY`, a plain one `HTTP_PROXY`, each falling
//! back to `ALL_PROXY`, and `NO_PROXY` exempts a host from both. A
//! proxied target is reached through an HTTP CONNECT tunnel carrying the
//! proxy URL's credentials as `Proxy-Authorization`; an `https://` proxy
//! is itself reached over TLS under `upstream.tls`. A SOCKS proxy is
//! refused rather than bypassed: reqwest is built without SOCKS support
//! here, so no upstream path can use one.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::OnceLock;
use std::task::{Context, Poll};

use http::Uri;
use hyper_util::client::legacy::connect::proxy::Tunnel;
use hyper_util::client::proxy::matcher::Matcher;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tower_service::Service;

pub trait Io: AsyncRead + AsyncWrite + Send + Unpin {}
impl<T: AsyncRead + AsyncWrite + Send + Unpin> Io for T {}

pub type UpstreamStream = Box<dyn Io>;

fn proxies() -> &'static Matcher {
    static PROXIES: OnceLock<Matcher> = OnceLock::new();
    PROXIES.get_or_init(Matcher::from_system)
}

/// Open a stream to `host:port`, directly or through the environment
/// proxy that takes it. The caller runs its own TLS over the result.
/// `host` is as an `http::Uri` spells it (an IPv6 literal in brackets).
pub async fn connect(host: &str, port: u16, secure: bool) -> io::Result<UpstreamStream> {
    let scheme = if secure { "https" } else { "http" };
