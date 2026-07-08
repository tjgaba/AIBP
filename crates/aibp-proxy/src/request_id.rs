use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderName, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;
use tracing::Instrument as _;
use uuid::Uuid;

use crate::state::ProxyState;

/// Response header carrying the gateway request id so a client can
/// correlate a response to its usage event (both key on this id).
pub(crate) const REQUEST_ID_HEADER: HeaderName = HeaderName::from_static("x-aibp-request-id");

/// The id minted when the caller supplies none. A UUID rather than
/// something shorter so an id the gateway generated is recognisable as
/// such next to one a caller chose.
pub(crate) fn new_request_id() -> String {
    Uuid::new_v4().to_string()
}

/// The correlation id a fronting proxy stamps on the requests it
/// forwards. `x-request-id` is what Envoy, nginx and the ingresses built
/// on them all emit by default, which is why it is fixed here rather than
/// configurable.
///
/// It is **recorded, never adopted**: whether a caller-supplied id becomes
/// this gateway's own `request_id` stays governed by
/// `proxy.request_id.accept_headers`, which by default takes only
/// `x-aibp-request-id`. So a deployment behind an ingress logs two ids
/// that mean different things — the ingress's `downstream_request_id` and
/// the gateway's `request_id` — and neither can be mistaken for the other.
/// When an operator does list this header in `accept_headers`, the two
/// carry the same value, which is the honest report of what happened.
const DOWNSTREAM_REQUEST_ID_HEADER: HeaderName = HeaderName::from_static("x-request-id");

/// Longest caller-supplied request id accepted. Matches cp-api's
/// `maxRequestIDLen`.
const MAX_REQUEST_ID_LEN: usize = 256;

/// Whether a caller-supplied request id may be used as-is.
///
/// MUST stay byte-identical to cp-api's `validRequestID`
/// (AIBP-Cloud internal/dpmgr/api/telemetry.go). This side decides what
/// to hand back to the caller and stamp on every usage event; that side
/// decides what to persist. If cp-api were stricter, a request the caller
/// was told succeeded — with this id in its `x-aibp-request-id` — would be
/// dropped at telemetry ingest and vanish from billing and /logs, which is
/// the failure AIBP-Cloud#1288 exists to remove.
///
/// Visible ASCII only (0x21..=0x7E): no control characters, no spaces, no
/// non-ASCII. Covers every id shape in the wild (UUID, ULID, `req_abc123`,
/// nginx `$request_id`) while keeping the value safe to echo back onto the
/// wire verbatim — in a response header, in the upstream request, and in a
/// telemetry field.
fn is_acceptable(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_REQUEST_ID_LEN
        && id.bytes().all(|b| (0x21..=0x7E).contains(&b))
}

/// The caller's request id, if they sent an acceptable one in a header the
/// operator allows it from. Headers are consulted in configured order and
/// the first acceptable value wins.
///
/// An unacceptable value is ignored rather than rejected: it arrives from
/// callers whose tracing predates the gateway, and failing their requests
/// over a correlation id would be a worse outcome than correlating them by
/// a minted one. The fallback is logged at debug so an operator chasing a
/// missing id has something to find.
fn client_request_id(headers: &axum::http::HeaderMap, accept: &[HeaderName]) -> Option<String> {
    for name in accept {
        let Some(raw) = headers.get(name) else {
            continue;
        };
        match raw.to_str() {
            Ok(id) if is_acceptable(id) => return Some(id.to_owned()),
            _ => {
                tracing::debug!(
                    header = %name,
                    "ignoring unusable client request id; minting one instead"
                );
            }
        }
    }
    None
}

/// The fronting proxy's own request id, when it sent an acceptable one.
///
/// Screened by the same [`is_acceptable`] rule as an adopted id: this
/// value is written into logs verbatim, so it has to be visible ASCII of
/// bounded length whether or not the gateway ever hands it back.
fn downstream_request_id(headers: &axum::http::HeaderMap) -> Option<&str> {
    headers
        .get(&DOWNSTREAM_REQUEST_ID_HEADER)
        .and_then(|raw| raw.to_str().ok())
        .filter(|id| is_acceptable(id))
}

/// The per-request correlation id, stashed in the request extensions by
/// [`ensure_request_id`] so every handler resolves the SAME id for both
/// its usage event and the response header. Handlers with a
/// [`ClientContext`](crate::client_ip::ClientContext) read it from there;
/// the few that don't take one use an `Extension<RequestId>` extractor.
#[derive(Debug, Clone)]
pub(crate) struct RequestId(pub String);

/// The downstream protocol, as a bounded label for the request span.
///
/// It rides the span alongside `peer` because it is the same kind of
/// fact — a property of the connection rather than of the request — and
/// so reaches the access log, the per-attempt `provider call completed`
/// line, and every diagnostic in between without 29 call sites having to
/// thread it down.
///
/// It is worth a field because the two protocols retire differently
/// during a drain, and an operator sizing
/// `terminationGracePeriodSeconds` has to know which they have: an
/// HTTP/1.1 connection retires itself through `Connection: close` as it
/// is used, while an HTTP/2 one retires on the GOAWAY the listener sends
/// when the drain starts (AIBP-Cloud#1395). Until this field existed
/// nothing the gateway logged said which a deployment was seeing.
///
/// The set is closed, so it is safe as a metric label too.
fn http_version_label(version: axum::http::Version) -> &'static str {
    match version {
        axum::http::Version::HTTP_09 => "0.9",
        axum::http::Version::HTTP_10 => "1.0",
        axum::http::Version::HTTP_11 => "1.1",
        axum::http::Version::HTTP_2 => "2",
        axum::http::Version::HTTP_3 => "3",
        _ => "other",
    }
}

/// Ingress+egress middleware that resolves the request id — the caller's
/// own when they supplied one, a fresh UUID otherwise — and gives every
/// proxied response an `x-aibp-request-id` header derived from the same id
/// the handler attributes its usage event to.
///
/// Reusing the caller's id (AIBP-Cloud#1288) happens HERE, at the single
/// mint point, which is what makes it hold everywhere at once: the response
/// header, every retry/failover attempt's usage event, the access log, the
/// tracing span, and the `x-aibp-request-id` each bridge sends upstream all
/// read this one value. A caller can therefore find a gateway request by an
/// id its own logs already carry, instead of keeping a second mapping.
///
/// The caller's copy of the header is still never forwarded upstream by the
/// `forward_client_headers` allowlist (`x-aibp-` is in
/// `NEVER_FORWARD_PREFIXES`); the bridges insert this resolved id
/// themselves, so the upstream sees exactly one value.
///
/// One shared mechanism instead of a per-handler header insert: the
/// family had drifted (some handlers set it, some didn't — chat /
/// completions / embeddings / responses / messages all shipped without
/// it in v0.3.0), which is exactly the kind of gap the
/// fix-the-whole-class rule exists to prevent. Minting here and reading
/// it back through `ClientContext` keeps the header equal to the
/// telemetry `request_id`, so the header is actually usable for
/// correlation rather than a second, unrelated id.
///
/// It also opens the request-scoped tracing span, so every log line a
/// request emits carries its `request_id` without each call site having
/// to thread one down (AIBP-Cloud#1060). That is what makes a deep
/// diagnostic — e.g. the Aliyun guardrail's `aliyun_request_id` — join
/// back to the `x-aibp-request-id` the caller was handed. The span is
/// attached to the future rather than entered with a guard: a guard held
/// across an await would leak the span onto whatever else the executor
/// runs on this thread.
///
/// Two connection-level identities ride the same span, for the same
/// reason and with the same reach — the access log, the per-attempt
/// `provider call completed` line, and every diagnostic in between:
///
/// - `peer`, the accepted socket's remote address INCLUDING its port — or,
///   when a trusted peer opened the connection with a PROXY protocol
///   header, the source address that header names. It
