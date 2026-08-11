//! Structured one-line access log — one line per request, success or error.
//! Keeping the call explicit rather than inside a tower layer means the
//! caller can attach `provider`, `requested_model`, `api_key_id`, and
//! `tokens` — fields the layer couldn't see.
//!
//! A field that reports the same figure as the request's terminal
//! `UsageEvent` is written under the event's name — `status_code`,
//! `error_class`, `requested_model`, `downstream_latency_ms` — so a line and
//! the row stored for the same `request_id` read the same way. The Rust
//! field names below predate that and are not what the line is keyed by.
//!
//! # When the line is written, and what that costs
//!
//! Exactly one line per request, whatever the outcome — but WHEN its fields
//! are settled differs by path, and that decides which fields can be filled
//! at all. Four cases:
//!
//! - **Non-streamed response** — built by the handler, on its way out, with
//!   everything it resolved available.
//! - **Streamed response** — NOT when the SSE head is handed to the server.
//!   The handler defers the line to the request's attribution cell
//!   (`attribution::defer_access_log`) and it is completed beside the
//!   request's TERMINAL usage event, at the point the stream's outcome is
//!   known: fully consumed, abandoned mid-stream, or dropped before its
//!   first poll. It therefore reports the same `status_code`, `error_class`
//!   and `error` as that event — a stream whose consumer walked away reads
//!   `499` / `client_disconnected` on both — and it can carry the token
//!   counts and `provider_request_id`, which only exist once the upstream
//!   has answered (AIBP-Cloud#1571).
//!
//!   The two relays of an open-ended binary body — `/v1/audio/speech` and
//!   `/v1/videos/{id}/content` — are completed at the relay's end the same
//!   way, so their `duration_ms` spans the relay like every other surface.
//! - **`/v1/realtime`** — the opposite extreme. The handler returns the
//!   WebSocket upgrade immediately; the line is written by `run_session` on
//!   a detached task once the session closes, so it carries the close status
//!   and the session's real token totals.
//! - **Caller hung up before the response head was written** — from
//!   `ClientCancelGuard::drop`, with no handler involved. Status is `499`,
//!   and the fields it can fill are the ones the request published to its
//!   attribution cell as it resolved: `requested_model`, `provider`, and the
//!   dispatched target (`upstream_model` + `provider_key_id`). The
//!   handler-side figures — tokens, `provider_request_id`, the routing
//!   counts — stay `None`, because the future was dropped before it could
//!   produce them. Such a request also emits a `499` usage event carrying
//!   the same identities, keyed by this `request_id`.
//!
//! So do not add a field whose value only exists once the upstream has
//! responded and expect it on every line: it is silently empty on the
//! cancelled ones, where the request never got that far.
//!
//! Whichever of those builds the line, it is WRITTEN once the response body
//! is finished with — fully handed to the HTTP server, or dropped because
//! the client went away — because that is the first moment the two body
//! sizes below are known. `/v1/realtime` and the head-phase cancel have no
//! response body to wait for and write theirs at once.
//!
//! # Body sizes
//!
//! - `request_body_bytes` is how many request-body bytes the gateway read
//!   from the client. The gateway never decompresses a request body, so
//!   this is both the size on the wire and the size it parsed. It is
//!   absent unless the body was read to its end: a request refused before
//!   its body was read (the `Content-Length` pre-check's `413`), a route
//!   that never reads one (most `GET`s), a client that hung up before or
//!   during the upload, and `/v1/realtime`, whose WebSocket has no HTTP
//!   body.
//! - `response_body_bytes` is every response-body byte handed to the HTTP
//!   server for the client — SSE framing and keep-alive heartbeats
//!   included, headers, chunked-transfer framing and TLS excluded. A
//!   client that disconnects mid-response gets what was handed over until
//!   then. It is absent only when no response head was written — the
//!   head-phase cancel line — and on `/v1/realtime`.
//!
//! A fifth case is not about WHEN the line is written but about what
//! happened: a **cache hit** is written from the handler like any other
//! buffered response, and contacted no upstream at all. Its line says so
//! through [`CacheAccessLog`], and the fields that describe a dispatch
//! (`upstream_model`, `provider_key_id`, `served_by_model`,
//! `provider_request_id`) report only what the request can honestly claim
//! without one — see `upstream_model` below.
//!
//! # `downstream_latency_ms` and `duration_ms` answer two different questions
//!
//! - `downstream_latency_ms` is what the CALLER waited for: the first token forwarded
//!   downstream on a streamed response, the complete response on a buffered
//!   one. It is the same figure, under the same name, as the request's
//!   terminal `UsageEvent` reports. Deliberately not the length of the stream
//!   (AIBP-Cloud#1394) — reading a minutes-long stream's wait as its
//!   time-to-first-token is what makes a working stream look like a
//!   connection sitting idle.
//! - `duration_ms` is how long the request occupied the gateway, arrival to
//!   last byte out. On a non-streamed request the two coincide; on a
//!   streamed one they differ by the whole length of the stream.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// `observability.access_log`, installed once by [`crate::init_tracing`].
/// Checked where every access-log line is written rather than expressed
/// as a filter directive, so no `RUST_LOG` spelling can bring the lines
/// back and no other event is affected.
static ENABLED: AtomicBool = AtomicBool::new(true);

pub(crate) fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// Canonical access-log fields, passed to [`log_access`].
///
/// Constructed at the point a request's outcome becomes known — which is not
/// the same moment, nor even the same caller, on every path. See the module
/// docs before assuming a field is available here.
#[derive(Debug, Clone)]
pub struct AccessLog<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub status: u16,
    /// What the caller waited for — see the module docs. On a streamed
    /// response this is time-to-first-token, NOT how long the stream ran.
    pub latency: Duration,
    /// How long the request occupied the gateway: from arrival to the point
    /// the request's outcome was settled — the end of the stream on a
    /// streamed response, the end of the relay on `/v1/audio/speech` and
    /// `/v1/videos/{id}/content`. Equal to `latency` on every other
    /// non-streamed response.
    pub duration: Duration,
    /// Vendor id of the target that served the request. Unlike the pair
    /// below it reports the `unknown` SENTINEL rather than being omitted
    /// when nothing resolved one — a cache hit on a Model Group, an
    /// ensemble — because it is the same string the Prometheus `provider`
    /// label carries for that request, where a label cannot be absent. The
    /// two are read together often enough that spelling one condition two
    /// ways costs more than the sentinel does; `cache_status` is what says
    /// whether the cache is the reason.
    pub provider: Option<&'a str>,
    /// The model name the CALLER addressed — for a routing group, the group
    /// itself, never the target it dispatched to. See `upstream_model`
    /// below for the other half.
    pub model: Option<&'a str>,
    /// The upstream model id of the target this request last selected, and
    /// the ProviderKey it dispatched through. `requested_model` alone cannot answer
    /// "which provider actually served this", and on a line written before
    /// any response exists — a `499` — nothing else names the target at all
    /// (AIBP-Cloud#1571). Both are `None` until a target was selected, and
    /// on the emitters that run detached from the request task.
    ///
    /// **A cache hit (`cache.status == "hit"`) selected no target**, and
    /// these two do not claim one. What a hit may still carry is the
    /// entry's own static mapping: a direct model's `model_name` and
    /// `provider_key_id` are properties of the row the caller addressed,
    /// true whether or not a request ever left the gateway. A Model Group
    /// has neither of its own, and nothing records which of its targets
    /// produced the stored entry, so a group's hit line carries neither
    /// field rather than naming a target that did not run.
    pub upstream_model: Option<&'a str>,
    pub provider_key_id: Option<&'a str>,
    pub api_key_id: Option<&'a str>,
    /// The three token columns, `total_tokens` cache-inclusive. All `None`
    /// on a token-less outcome. A writer inside a request that does not
    /// read the counts itself leaves them `None`, and the request's terminal
    /// usage event fills them in before the line is written
    /// ([`AccessLogRecord::fill_tokens_if_absent`]).
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub request_id: &'a str,
    /// Provider response object `id` of the attempt that served the request
    /// — OpenAI's `chat.completion.id`, Anthropic's message `id`,
    /// `/v1/responses`' `resp_…`. Distinct from `request_id` (this
    /// gateway's own id) and from the provider's HTTP transport header id;
    /// none of the three may overwrite another (AIBP-Cloud#1289).
    ///
    /// `None` whenever no id exists by the time this line is written:
    /// the request never reached an upstream (guardrail block,
    /// pre-dispatch error), it was served from cache, or the endpoint's
    /// provider response carries no id at all (embeddings / audio /
    /// images / count_tokens). A **streamed** response does carry it —
    /// the id arrives in the first frame and the line is written at the
    /// stream's end (AIBP-Cloud#1571) — unless the caller walked away
    /// before that frame. Mid-stream-failed-over calls are covered by the
    /// per-attempt `provider call completed` line (see
    /// `UsageSink::try_emit`), which shares this `request_id`.
    pub provider_request_id: Option<&'a str>,
    /// Routing target that ultimately served the request (the winning
    /// attempt's display name). `None` for direct models / cache hits.
    pub served_by_model: Option<&'a str>,
    /// Total upstream attempts made (initial + retries + fallbacks).
    pub routing_attempt_count: Option<u32>,
    /// How many attempts moved to a different target. Per #655 the
    /// per-attempt detail lives in telemetry (per-attempt UsageEvents),
    /// not in this one-line-per-request access log.
    pub routing_fallback_count: Option<u32>,
    /// Stable failure class (`ProxyError::kind`) — `None` on success.
    /// Machine-readable so an operator can filter or alert on a class
    /// without parsing the free-text message below.
    pub error_kind: Option<&'a str>,
    /// Why the request failed — `None` on success. Without it a 5xx line
    /// carries only `status_code` + `downstream_latency_ms`, which is the same shape for a
    /// kernel-level connect timeout, an upstream 500, and a blocked
    /// guardrail (AIBP-Cloud#1093).
    pub error: Option<&'a str>,
    /// What the request was, on the `/mcp` endpoints — `None` everywhere
    /// else. MCP tunnels every operation through one `POST`, so `method` and
    /// `path` alone describe nothing (#1181).
    pub mcp: Option<McpAccessLog<'a>>,
    /// How the response cache answered — `None` on every line that had no
    /// cache decision to report. See [`CacheAccessLog`].
    pub cache: Option<CacheAccessLog<'a>>,
    /// Request-body bytes the gateway read — `None` unless the body was
    /// read to its end. See the module docs.
    pub request_body_bytes: Option<u64>,
    /// Response-body bytes handed to the HTTP server — `None` when no
    /// response head was written. See the module docs.
    pub response_body_bytes: Option<u64>,
}

/// The response-cache half of an access-log line (AIBP-Cloud#1571).
///
/// Only `/v1/chat/completions` caches responses, and only its buffered
/// exit reports one: a streamed response is never cached, and a line
/// written before the handler produced a response — an error, a `499` —
/// had no cache decision to report at all.
///
/// Without it the line has NO marker for a cache hit, so a request served
/// entirely out of Redis is indistinguishable from one that went to the
/// provider except by the absence of fields that are also absent for other
/// reasons. The two names match the usage event's `cache_status` /
/// `cache_hit_layer` exactly, so a line and the row cp-api stores for the
/// same `request_id` read the same way.
#[derive(Debug, Clone, Default)]
pub struct CacheAccessLog<'a> {
    /// `disabled` / `miss` / `hit` / `bypass`, as the usage event spells
    /// it.
    pub status: &'a str,
    /// Which matching layer served a hit — `exact` or `semantic`. `None`
    /// on every non-hit status.
    pub hit_layer: Option<&'a str>,
}

/// Why a request addressed to a semantic router was not served by a
