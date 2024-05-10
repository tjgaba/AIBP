//! etcd sub-clients configured with this gateway's gRPC decode limit.
//!
//! `Client::get` / `Client::watch` delegate to sub-clients the `Client`
//! keeps private, and `Client::kv_client()` / `watch_client()` hand back
//! clones — so the decode limit can only be raised on the sub-client that
//! actually issues the call. Every etcd read the gateway itself makes is
//! built here so no call site can drift back onto tonic's default; test
//! fixtures that talk to etcd directly are their own business.

use etcd_client::{Client, ConnectOptions, Error as EtcdError, KvClient, WatchClient};
use std::error::Error as StdError;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::Mutex;

/// Maximum size, in bytes, of a gRPC message decoded from etcd.
///
/// The gateway reads its whole configuration set in a single range
/// response and keeps it resident in memory, so tonic's 4 MiB default is
/// really a cap on how much configuration a deployment may hold — and
/// crossing it is unrecoverable on its own: the supervisor backs off and
/// re-issues the identical oversized range forever. Any finite ceiling
/// would only move that failure to a larger config set, so the limit goes
/// to `i32::MAX`, the conventional ceiling for a gRPC message size.
///
/// The trade-off that buys: an oversized length prefix is no longer
/// rejected before the buffer for it is reserved. The peer is the etcd
/// the operator configured, whose entire contents this process already
/// trusts and holds resident, so the ceiling was never what stood between
/// it and this gateway's memory.
pub const MAX_DECODING_MESSAGE_SIZE: usize = i32::MAX as usize;

/// KV client for reads under [`MAX_DECODING_MESSAGE_SIZE`].
pub fn kv_client(client: &Client) -> KvClient {
    client
        .kv_client()
        .max_decoding_message_size(MAX_DECODING_MESSAGE_SIZE)
}

/// Watch client for streams under [`MAX_DECODING_MESSAGE_SIZE`].
pub fn watch_client(client: &Client) -> WatchClient {
    client
        .watch_client()
        .max_decoding_message_size(MAX_DECODING_MESSAGE_SIZE)
}

/// Flatten an error and its source chain into a single readable line.
/// Without this, tonic surfaces opaque strings like "dns error" while
/// the real cause (`getaddrinfo: Name or service not known`, TLS
/// handshake reason, …) hides in `.source()`. The supervisor logs
/// the returned string, so CI triage gets the full picture.
/// The readable cause of one `etcd-client` failure.
///
/// `etcd_client::Error` implements `Error` without `source()`, so
/// [`format_error_chain`] alone stops at its own `Display` and the cause
/// that matters — the transport error under a tonic `Status`, and the
/// `getaddrinfo` / TLS reason under that — never appears. Reach into the
/// payload to get there.
pub(crate) fn format_etcd_error(err: &EtcdError) -> String {
    let mut out = format_error_chain(err);
    if let EtcdError::GRpcStatus(status) = err {
        if let Some(source) = StdError::source(status) {
            let chain = format_error_chain(source);
            if !chain.is_empty() && !out.ends_with(&chain) {
                out.push_str(": ");
                out.push_str(&chain);
            }
        }
    }
    out
}

pub(crate) fn format_error_chain(err: &(dyn StdError + 'static)) -> String {
    let mut out = err.to_string();
    let mut cur = err.source();
    while let Some(next) = cur {
        let s = next.to_string();
        if !s.is_empty() && !out.ends_with(&s) {
            out.push_str(": ");
            out.push_str(&s);
        }
        cur = next.source();
    }
    out
}

/// Why a dial failed, split by the only distinction that changes what the
/// gateway should do about it.
///
/// The two are not interchangeable. An etcd that cannot be reached comes
/// back on its own and the gateway must wait for it; credentials etcd has
/// refused never start working, and waiting on them turns a configuration
/// mistake into a gateway that is up and permanently empty.
#[derive(Debug, thiserror::Error)]
pub enum ConnectError {
    /// No server answered: TCP refused, DNS failure, TLS handshake
    /// failure, an expired `etcd.dial_timeout_ms`, or an etcd that is up
    /// but cannot serve (no leader, shutting down). Retryable.
    #[error("etcd did not answer: {0}")]
    Unreachable(String),
    /// etcd answered and refused — a wrong user or password, a user
    /// without the required permission, credentials sent to a cluster
    /// with authentication disabled — or the endpoints are not usable at
    /// all (unparseable URI, empty list). Retrying cannot change any of
    /// these, so they are fatal at boot.
    #[error("etcd refused the connection: {0}")]
    Rejected(String),
    /// etcd answered and refused *the token this connection is using*,
    /// not the configured credentials: the gateway authenticated once
    /// and etcd has since forgotten that token. Either the token's
    /// `--auth-token-ttl` elapsed — it is refreshed by use, so only an
    /// idle connection reaches it — or etcd's token store was cleared:
    /// authentication re-enabled on the cluster, a JWT signing key
    /// regenerated at startup, a member brought up on an empty data
    /// directory.
    ///
    /// Kept apart from [`Self::Rejected`] because the two need opposite
    /// handling. A refused credential never becomes a good one, so
    /// waiting on it is what turns a typo into a permanently empty
    /// gateway. A forgotten token is cured by the one thing the gateway
    /// has not done since it started: authenticate again. See
    /// [`LazyEtcdClient::call`].
    #[error("etcd rejected the connection's auth token: {0}")]
    Unauthenticated(String),
}

/// Canonical gRPC status codes, as sent on the wire
/// (<https://grpc.io/docs/guides/status-codes/>). Compared numerically so
/// this crate does not have to depend on — and keep in step with — the
/// exact `tonic` release `etcd-client` builds against.
const GRPC_CANCELLED: i32 = 1;
const GRPC_UNKNOWN: i32 = 2;
const GRPC_DEADLINE_EXCEEDED: i32 = 4;
const GRPC_RESOURCE_EXHAUSTED: i32 = 8;
const GRPC_ABORTED: i32 = 10;
const GRPC_INTERNAL: i32 = 13;
const GRPC_UNAVAILABLE: i32 = 14;
const GRPC_INVALID_ARGUMENT: i32 = 3;
const GRPC_UNAUTHENTICATED: i32 = 16;

/// etcd's own error strings for the two answers that mean "the token you
/// sent is stale" but arrive as `InvalidArgument`, sharing a status code
/// with "your password is wrong".
///
/// **Do not replace these with a status-code check, and do not delete
/// them as a fragile string match.** The text *is* the signal here.
/// etcd's own reference client recovers these errors the same way: its
/// `rpctypes.Error()` maps a gRPC error back to a typed one through a
/// table keyed on the error string, and `shouldRefreshToken` in the v3
/// client's retry interceptor then treats exactly these two, plus
/// `Unauthenticated`, as "re-authenticate and retry" — while
/// deliberately leaving `authentication failed, invalid user ID or
/// password` out. This match is that list, matched the way the
/// reference implementation matches it.
///
/// - `revision of auth store is old` — the deployment-facing one, and
///   the reason this matters. Under `--auth-token jwt` (what a
///   multi-member cluster runs) **any** change to the auth store bumps
///   its revision, and every token issued before it is refused from that
///   moment: one `etcdctl user add` on the cluster and a gateway can no
///   longer read its configuration until it authenticates again.
///   Verified against etcd 3.5.18.
/// - `user name is empty` — carried for parity with the reference
///   client, which refreshes on it too. No reachable scenario was
///   constructed for it here; it is included because it fails in the
///   safe direction (one extra re-authentication) and because a list
///   that silently drops one of upstream's three arms is the kind of
///   difference nobody finds later.
const STALE_TOKEN_MESSAGES: [&str; 2] = [
    "etcdserver: revision of auth store is old",
    "etcdserver: user name is empty",
];

fn is_stale_token(message: &str) -> bool {
    STALE_TOKEN_MESSAGES.iter().any(|m| message.contains(m))
}

impl ConnectError {
    /// The flattened cause, without this type's own framing — so a
    /// caller that re-reports it under its own wording does not stack
    /// two prefixes in front of what etcd actually said.
    pub fn detail(&self) -> &str {
        match self {
            Self::Unreachable(detail) | Self::Rejected(detail) | Self::Unauthenticated(detail) => {
                detail
            }
        }
    }
}

/// Sort one `etcd-client` failure into [`ConnectError`].
///
/// The split is structural, on the gRPC status code — never on the text
/// of a message. Verified against etcd 3.5 and etcd-client 0.14: a
/// refused TCP connect, a DNS failure and a failed TLS handshake all
/// arrive as `GRpcStatus` with code `Unavailable` (tonic manufactures
/// the status locally; the message is "tcp connect error" / "dns error"
/// / "tls handshake eof"), while a wrong password arrives as
/// `InvalidArgument` carrying etcd's own "authentication failed, invalid
/// user ID or password".
///
/// Used on the reads too, not only on the dial. Which failures etcd
/// answers *where* is not something a caller can assume: a user whose
/// password is wrong is refused by `Authenticate`, but a user who
/// authenticates and lacks the permission is refused by the range read
/// (`PermissionDenied`), and a token etcd has stopped holding is refused
/// by every later call (`Unauthenticated`). Classifying only the dial
/// would report those as ordinary transport trouble.
///
/// This is what the safety condition behind re-authenticating rests on.
/// A wrong user or password is answered on `Authenticate` with
/// `InvalidArgument` carrying `etcdserver: authentication failed, invalid
/// user ID or password`, and a user without the rights with
/// `PermissionDenied`; neither can reach the retry path however many
/// times it is presented.
///
/// `InvalidArgument` is not only that, though, which is why two of its
/// members are named by message below. See [`STALE_TOKEN_MESSAGES`].
pub(crate) fn classify(err: &EtcdError) -> ConnectError {
    let detail = format_etcd_error(err);
    match err {
        // The call never reached a server.
        EtcdError::TransportError(_) | EtcdError::IoError(_) => ConnectError::Unreachable(detail),
        EtcdError::GRpcStatus(status) => match status.code() as i32 {
            // `Unavailable` is both what tonic synthesises for every
            // failure to reach a server and what etcd itself answers
            // while it has no leader or is stopping. `DeadlineExceeded`
            // is a call that ran out of time. `Unknown` and `Internal`
            // are what a connection broken mid-call surfaces as.
            // `Cancelled` and `Aborted` are what a peer or an
            // intermediary resetting the stream produces — an ingress in
            // front of etcd restarting looks like this — and
            // `ResourceExhausted` is an etcd throttling a fleet of
            // gateways that all restarted at once. None of them is an
