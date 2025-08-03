//! PROXY protocol v1 / v2 on the proxy listeners (AIBP-Cloud#1915).
//!
//! A layer-4 load balancer that rewrites the source address can prepend a
//! PROXY header naming the original client. The header is detected, not
//! configured: a connection that does not start with either signature is
//! served exactly as before, which is what keeps platform probes (which
//! never send one) working on the same port. A header is honoured only
//! from a socket peer inside `proxy.real_ip.trusted_proxies`; from anyone
//! else it is refused, since honouring it would let any client name its
//! own address.
//!
//! Spec: <https://www.haproxy.org/download/2.9/doc/proxy-protocol.txt>.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use ipnet::IpNet;
use tokio::io::{AsyncRead, AsyncReadExt};

const V2_SIGNATURE: &[u8; 12] = b"\r\n\r\n\0\r\nQUIT\n";
const V1_PREFIX: &[u8; 6] = b"PROXY ";
/// Spec §2.1: the longest v1 line, CRLF included.
const V1_MAX_LEN: usize = 107;
/// The fixed v2 prefix: signature, version/command, family, length.
const V2_FIXED_LEN: usize = 16;
/// Upper bound on a whole v2 header. The address block is at most 216
/// bytes (AF_UNIX); the rest is TLVs, which this gateway ignores, so a
/// length beyond this is refused rather than buffered.
const V2_MAX_LEN: usize = 4096;

/// Why a connection that opened with a PROXY header is refused.
#[derive(Debug)]
pub(crate) enum Refused {
    /// The socket peer is not in `proxy.real_ip.trusted_proxies`.
    Untrusted,
    /// The header is malformed or truncated.
    Malformed(&'static str),
    /// The read itself failed (reset, timeout before a header showed up).
    Io(std::io::Error),
}

#[derive(Debug, PartialEq, Eq)]
enum Detected {
    NeedMore,
    None,
    V1,
    V2,
}

fn detect(buf: &[u8]) -> Detected {
    let prefix_of = |sig: &[u8]| {
        let n = buf.len().min(sig.len());
        buf[..n] == sig[..n]
    };
    if buf.starts_with(V2_SIGNATURE) {
        Detected::V2
    } else if buf.starts_with(V1_PREFIX) {
        Detected::V1
    } else if buf.is_empty() || prefix_of(V2_SIGNATURE) || prefix_of(V1_PREFIX) {
        Detected::NeedMore
    } else {
        Detected::None
    }
}

/// Read a PROXY header off the front of `stream` if it carries one.
///
/// Returns the peer the connection should be attributed to — the header's
/// source address, or `socket_peer` when there is no header or the header
/// names none (v2 `LOCAL`, an unspecified family, v1 `UNKNOWN`) — and the
/// bytes read past the header, which the caller must replay ahead of the
/// stream so TLS / HTTP see it from the byte after the header.
///
/// `timeout` bounds the whole read, header included.
pub(crate) async fn read<S: AsyncRead + Unpin>(
    stream: &mut S,
    socket_peer: SocketAddr,
    trusted: &[IpNet],
    timeout: Option<Duration>,
) -> Result<(SocketAddr, Vec<u8>), Refused> {
    let deadline = timeout.map(|d| tokio::time::Instant::now() + d);
    let mut buf = Vec::with_capacity(256);
    let mut chunk = [0u8; 512];

    let version = loop {
        match detect(&buf) {
            Detected::NeedMore => {}
            Detected::None => return Ok((socket_peer, buf)),
            Detected::V1 => break Detected::V1,
            Detected::V2 => break Detected::V2,
        }
        let n = read_by(stream, &mut chunk, deadline)
            .await
            .map_err(Refused::Io)?;
        if n == 0 {
            // Closed before the first bytes could be told apart from a
            // signature: nothing to honour, and whatever follows reports
            // the closed connection exactly as it does without a header.
            return Ok((socket_peer, buf));
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    if !trusted.iter().any(|net| net.contains(&socket_peer.ip())) {
        return Err(Refused::Untrusted);
    }

    loop {
        let parsed = match version {
            Detected::V1 => parse_v1(&buf),
            _ => parse_v2(&buf),
