//! Request-owned trace identity for the OTLP export path (AIBP-Cloud#1279).
//!
//! Before this module every exported span minted fresh random trace/span
//! ids inside the encoder — which runs inside the sink pipeline's retry
//! loop, so a transient delivery failure re-encoded the batch and a
//! receiver that dedups on span id saw N distinct spans for one attempt.
//! And with every span its own root, the per-attempt events of one
//! request (#655) joined only on the `aibp.request_id` attribute, which
//! no trace waterfall understands.
//!
//! The fix is ownership: a [`RequestTraceBundle`] is minted ONCE per
//! request (by the proxy's request-id middleware, the same single mint
//! point the request id itself uses), carries the trace id, the SERVER
//! span id, the logical GenAI span id and one span id per upstream
//! attempt, and rides into the sink layer as an immutable
//! [`TraceEmission`] snapshot on each record — so a delivery retry
//! re-encodes byte-identical ids, and every exporter sees the same trace.
//!
//! Wire vocabulary follows W3C Trace Context Level 1
//! (<https://www.w3.org/TR/trace-context/>): `traceparent` version 00,
//! 16-byte trace id / 8-byte parent id, lowercase hex. Ingestion is
//! strict — anything malformed degrades to a locally-rooted trace and the
//! caller's `tracestate` is discarded with it, so an upstream proxy that
//! mangles the header can never smuggle a zero id or mixed-case hex into
//! the export.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The W3C `traceparent` request header (Trace Context Level 1 §3.2).
pub const TRACEPARENT_HEADER: &str = "traceparent";
/// The W3C `tracestate` request header (Trace Context Level 1 §3.3).
pub const TRACESTATE_HEADER: &str = "tracestate";

/// Longest accepted `tracestate` value. The spec permits up to 32 list
/// members; 512 bytes covers every real-world vendor chain while keeping
/// a hostile caller from riding kilobytes into every exported span.
const MAX_TRACESTATE_BYTES: usize = 512;

/// A 16-byte W3C trace id. All-zero is invalid per spec and unrepresentable
/// through the public constructors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceId(pub [u8; 16]);

/// An 8-byte W3C span id. All-zero is invalid per spec and unrepresentable
/// through the public constructors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanId(pub [u8; 8]);

impl TraceId {
    /// 16 random bytes. UUIDv4 gives 122 random bits, which is the same
    /// source the request-id mint uses; the 6 version/variant bits are an
    /// acceptable loss for an id whose only job is uniqueness.
    pub fn random() -> Self {
        Self(*uuid::Uuid::new_v4().as_bytes())
    }

    /// 32 lowercase-hex chars, the OTLP/JSON and W3C wire form.
    pub fn to_hex(self) -> String {
        hex_lower(&self.0)
    }
}

impl SpanId {
    pub fn random() -> Self {
        let b = uuid::Uuid::new_v4();
        let b = b.as_bytes();
        Self([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }

    /// 16 lowercase-hex chars, the OTLP/JSON and W3C wire form.
    pub fn to_hex(self) -> String {
        hex_lower(&self.0)
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        // Infallible for String.
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// A validated inbound W3C trace context — the caller's own tracing,
/// which the request's SERVER span parents under so the caller's backend
/// shows the gateway inside the caller's trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTraceContext {
    pub trace_id: TraceId,
    pub parent_span_id: SpanId,
    /// The verbatim `trace-flags` octet. The encoder ORs its W3C-defined
    /// non-sampled bits (today only `random`, 0x02) into the SERVER span's
    /// exported flags; the `sampled` bit is deliberately NOT consulted by
    /// the exporter's own sampling — the operator's `sample_rate` stays
    /// authoritative, so an inbound `sampled=1` cannot force export past
    /// `sample_rate=0`.
    pub flags: u8,
    /// The caller's `tracestate`, kept only when the `traceparent` it
    /// travelled with was valid (spec: state is meaningless without its
    /// parent) and it passed the charset/length screen.
    pub tracestate: Option<String>,
}

/// Strictly parse one `traceparent` header value (W3C Trace Context
/// Level 1 §3.2). Accepted shape is exactly the version-00 form:
///
/// ```text
/// 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
/// ```
///
/// Anything else — wrong length, uppercase hex, an unknown or `ff`
/// version, an all-zero trace or parent id — yields `None` and the
/// request gets a locally-rooted trace. The spec permits leniently
/// parsing future versions; a trust boundary does not: a value this
/// gateway will attach its own telemetry under has to be one it fully
/// understands.
pub fn parse_traceparent(value: &str) -> Option<(TraceId, SpanId, u8)> {
    let b = value.as_bytes();
    if b.len() != 55 || b[2] != b'-' || b[35] != b'-' || b[52] != b'-' {
        return None;
    }
    // Version: exactly "00". This also rejects "ff" (forbidden by spec)
    // and any future version we have not reviewed.
    if &value[0..2] != "00" {
        return None;
    }
    let trace_id = hex_bytes::<16>(&value[3..35])?;
    let parent_id = hex_bytes::<8>(&value[36..52])?;
    let flags = hex_bytes::<1>(&value[53..55])?[0];
    if trace_id == [0u8; 16] || parent_id == [0u8; 8] {
        return None;
    }
    Some((TraceId(trace_id), SpanId(parent_id), flags))
}

/// Decode exactly `2 * N` lowercase-hex chars. Uppercase is rejected —
/// the W3C wire form is lowercase-only and a mixed-case value signals a
/// producer we should not trust to have composed the rest correctly.
fn hex_bytes<const N: usize>(s: &str) -> Option<[u8; N]> {
    let b = s.as_bytes();
    if b.len() != N * 2 {
        return None;
    }
    let mut out = [0u8; N];
    for (i, chunk) in b.chunks_exact(2).enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    }
}

/// Screen a combined `tracestate` value: printable ASCII (0x20..=0x7E),
/// non-empty, within [`MAX_TRACESTATE_BYTES`]. The list-member grammar is
/// deliberately not enforced beyond that — the value is forwarded opaque
/// into the exported span's `traceState`, never interpreted.
pub fn screen_tracestate(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_TRACESTATE_BYTES
        || !trimmed.bytes().all(|b| (0x20..=0x7E).contains(&b))
    {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Wall-clock nanosecond timestamps measured on a monotonic base.
///
/// The wall clock is read ONCE, at request start; every later timestamp is
/// that base plus a monotonic `Instant` offset. This is what makes child
/// spans provably bracketed by their parents — a wall-clock step (NTP)
/// mid-request cannot reorder them — and what replaces the old
/// `occurred_at - latency` reconstruction, whose whole-second stamp put
/// ±1s of error on every span's absolute placement.
#[derive(Debug, Clone, Copy)]
pub struct TraceClock {
    base_unix_nanos: u64,
    base: Instant,
}

impl TraceClock {
    pub fn start() -> Self {
        let base_unix_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
            .unwrap_or(0);
        Self {
            base_unix_nanos,
            base: Instant::now(),
        }
    }

    /// Nanoseconds since the Unix epoch, now.
    pub fn now_unix_nanos(&self) -> u64 {
        self.base_unix_nanos
            .saturating_add(self.base.elapsed().as_nanos().min(u64::MAX as u128) as u64)
    }
}

/// One upstream attempt's span identity and real dispatch boundaries.
#[derive(Debug, Clone, Copy)]
struct AttemptSpan {
    span_id: SpanId,
    start_unix_nano: u64,
    /// Stamped when the attempt settles ([`RequestTraceBundle::end_attempt`]);
    /// `None` for an attempt still in flight at emission time.
