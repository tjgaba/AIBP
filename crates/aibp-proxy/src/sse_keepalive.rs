//! Downstream SSE heartbeat for streaming responses (AIBP-Cloud#1126).
//!
//! A model that takes a long time to produce its first token leaves the
//! response connection silent, and a proxy between the client and the
//! gateway can decide the connection is idle and drop it. Emitting an SSE
//! comment on that silence keeps bytes moving without changing what the
//! client parses.
//!
//! The interval is a deployment property — it depends on what sits in
//! front of the gateway, not on which model was asked — so it is process-
//! wide, installed once at boot by [`init`], the same shape
//! `aibp_gateway::upstream_http` uses for the outbound connection layer.

use std::sync::OnceLock;
use std::time::Duration;

use bytes::Bytes;
use futures::{Stream, StreamExt};

/// An SSE comment line. Valid mid-stream, ignored by every conforming
/// client, and the same bytes axum's `Sse` keep-alive writes by default,
/// so a bridged and a passthrough stream heartbeat identically.
const HEARTBEAT: &[u8] = b":\n\n";

static INTERVAL: OnceLock<Option<Duration>> = OnceLock::new();

/// Install the process-wide heartbeat interval. `None` disables it.
/// Called once during boot, before any streaming response is built; later
/// calls are ignored.
pub fn init(interval: Option<Duration>) {
    let _ = INTERVAL.set(interval);
}

/// The active interval, defaulting to `DownstreamConfig`'s 15s when
/// [`init`] was never called (unit tests, embedded uses).
pub(crate) fn interval() -> Option<Duration> {
    *INTERVAL.get_or_init(|| Some(Duration::from_secs(15)))
}

/// Wrap an SSE byte stream so a silence longer than `interval` emits a
/// heartbeat comment instead of nothing. `None` returns a pass-through.
///
/// Only for streams the client parses as `text/event-stream`; injecting a
/// comment into an opaque binary passthrough (audio, images) would corrupt
/// it.
///
/// Unlike [`crate::stream_timeout::with_read_timeout_bytes`], which ends
/// the stream when the upstream goes quiet for too long, this keeps
