//! What the request has committed to upstream, for the terminal emitters
//! that cannot see it.
//!
//! Two of them run without the values the rest of the request already
//! resolved:
//!
//! - the client-cancel guard in `record_request_telemetry` is armed in
//!   middleware — before auth, body parsing and model resolution — and
//!   fires from `Drop` once the handler future has been dropped, so it
//!   could only ever label `endpoint` (AIBP-Cloud#1317);
//! - every handler's failure branch holds a `ProxyError`, which carries
//!   no upstream identity. A request that reached a real provider and
//!   came back 502 therefore reported `provider="unknown"` on the same
//!   series its successes report the real provider, which puts successes
//!   and failures of one ProviderKey in different time series and makes
//!   a per-provider failure rate meaningless (AIBP-Cloud#1325).
//!
//! Both read the cell the telemetry middleware installs for the request.
//! Writes ride the two resolution chokepoints every endpoint already goes
//! through — [`crate::model_resolve::resolve_model`] for the model the
//! caller addressed and [`crate::dispatch::resolve_provider_key`] for the
//! target about to be dispatched to — so a new endpoint is attributed
//! without opting in, and a retry / fallback loop leaves the LAST target
//! it selected behind, which is the attempt the client's error came from.
//!
//! It is a task-local rather than a threaded parameter because the cancel
//! guard reads it from outside the handler entirely. A write with no
//! scope installed (background health checks, unit tests) is dropped.
//!
//! [`CancelContext`] is the same idea carried one step further. The cancel
//! guard does not only LABEL a cancelled request any more — it emits the
//! request's usage events, because the handler code that would have done so
//! is continuation code that a dropped future never runs (AIBP-Cloud#1571).
//! That needs more than labels: the caller's identity, the attempt that was
//! in flight, and the attempts that already failed. All of it is written at
//! chokepoints the handlers already pass through — the [`ClientContext`]
//! extractor, [`crate::model_resolve::resolve_model`], and
//! [`crate::attempt::RoutingTelemetry`] — so no endpoint has to opt in and
//! none of them can drift out.
//!
//! The cell carries one more thing for the same reason: a streamed
//! response's access-log LINE ([`PendingAccessLog`]). Its handler returns
//! when the head goes out, minutes before the request ends, so the line is
//! parked here and completed by whichever terminal emitter ends the request.
//!
//! And every request's line, streamed or not, is WRITTEN from here: the
//! telemetry middleware counts the request and response body bytes where
//! they cross its outermost layer, and those counts are only final once
//! the response body is finished with. So [`emit_access_log`] holds the
//! completed line on the cell, and the middleware's guard writes it with
//! both sizes when it finishes the request ([`RequestAttribution::finish`]).
//!
//! It is kept BESIDE [`Resolved`] rather than inside it because every
//! failed request reads `Resolved` back by value for its metric labels
//! ([`current`]); folding a `Vec<AttemptRecord>` and a `ClientContext` into
//! that clone would put the cancel path's cost on every error path.

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aibp_core::Model;

use crate::attempt::AttemptRecord;
use crate::client_ip::ClientContext;

/// What the request resolved, as it resolved it. An empty field means
/// "never got there", which readers render as the `unknown` label value
/// the request families already use for the same condition.
#[derive(Clone, Default)]
pub(crate) struct Resolved {
    /// The model name the CALLER addressed — raw, so it must be bounded
    /// through `usage_attr::metric_model_label` before it becomes a
    /// label (#451). Kept raw here because the bounding needs a snapshot
    /// and only the readers have one.
    pub requested_model: String,
    /// Id of the entry `requested_model` resolved to — for a routing group,
    /// semantic router or ensemble the group's own id, never a target's.
    pub requested_model_id: String,
    /// Vendor id of the last target the request selected.
    pub provider: String,
    /// That target's upstream model id.
    pub upstream_model: String,
    /// That target's ProviderKey id. The readable name is resolved from
    /// it at read time, so the pair is byte-identical to the one the
    /// success path emits.
    pub provider_key_id: String,
    /// Which cache layer answered this request, once one has — `Some`
    /// exactly when the response came out of the cache.
    ///
    /// It sits beside the target fields because it is the same fact from
    /// the other side: nothing was dispatched to BECAUSE the cache
    /// answered. Both exits from a hit need it and only one of them can
    /// see the cache — the output guardrail can still refuse a stored
    /// body, and that request leaves through the handler's error branch,
    /// which holds a `ProxyError` and no cache verdict at all
    /// (AIBP-Cloud#1571).
    pub cache_hit_layer: Option<&'static str>,
}

/// One upstream attempt that has begun and not yet settled.
///
/// The winning-or-failing outcome is what turns this into an
/// [`AttemptRecord`]; until then it is all a cancelled request can say about
/// the target it was waiting on.
#[derive(Clone)]
pub(crate) struct InFlightAttempt {
    /// 0-based attempt index within the request.
    pub index: u32,
    /// `"initial"` / `"retry"` / `"fallback"` — see
    /// [`crate::attempt::RoutingTelemetry::begin_attempt`].
    pub kind: &'static str,
    /// Routing target display name; empty for a direct model, exactly as
    /// [`AttemptRecord::target_model`] spells it.
    pub target_model: String,
    /// UUID of the concrete Model row this attempt dispatched to.
    pub model_id: String,
}

/// The attempt that WON, once it has settled.
///
/// Its own event is written by the handler after the response is processed
/// — so on the cancel path it was never written at all, and unlike a failed
/// attempt there is no row of this request already carrying its index. That
/// is what lets the terminal event name it in full.
#[derive(Clone)]
pub(crate) struct SettledWinner {
    pub index: u32,
    pub kind: &'static str,
    pub target_model: String,
    pub model_id: String,
    /// The attempt's own measured duration, as recorded. Taken from the
    /// record rather than measured here, so it does not absorb the
    /// post-dispatch work (the output scan, the cache write) the cancel
    /// actually landed in.
    pub latency_ms: u32,
}

/// What a route that never names a model reports in place of one.
///
/// `/mcp`, `/a2a/:agent` and the passthrough namespace tunnel to an upstream
/// the caller addressed by route rather than by model, and their own usage
/// events are attributed by those names instead. A cancelled request on one
/// of them has to carry the same ones, or its row is the only one of that
/// family an operator cannot tell apart from any other (AIBP-Cloud#1571).
/// Every field is empty on the model-named families.
#[derive(Clone, Default)]
pub(crate) struct RouteIdentity {
    pub passthrough_route: String,
    pub mcp_server: String,
    /// The tool the JSON-RPC body named, once it has been parsed — a cancel
    /// landing before that leaves it empty rather than guessing.
    pub mcp_tool: String,
    pub a2a_agent: String,
    /// The caller's raw JSON-RPC method, unbounded by nature.
    pub a2a_method: String,
    /// The canonical operation that method names, from a fixed set — what a
    /// per-operation figure groups by, and what the completed row carries.
    pub a2a_operation: String,
}

/// What a cancelled request needs to emit its own usage events. See the
/// module docs for why it does not live in [`Resolved`].
#[derive(Default)]
pub(crate) struct CancelContext {
    /// The caller, as the [`ClientContext`] extractor resolved it. `None`
    /// on the routes that resolve their principal themselves — `/mcp` and
    /// `/a2a` never run that extractor — where [`auth`](Self::auth) carries
    /// the identity instead and the two IP-derived fields stay empty,
    /// exactly as those families' own events leave them.
    pub client: Option<ClientContext>,
    /// The authenticated principal, from the one extractor every
    /// authenticated route passes through. Carries the caller identity and
    /// the anonymous flag for the families that build no [`ClientContext`].
    pub auth: Option<crate::auth::AuthenticatedKey>,
    /// See [`RouteIdentity`].
    pub route: RouteIdentity,
    /// `UsageEvent::request_headers`, from [`note_client`] or, on `/mcp`
    /// and `/a2a`, from [`note_request_headers`].
    pub request_headers: std::collections::BTreeMap<String, String>,
    /// The surface the request RESOLVED, when the path cannot say.
    ///
    /// The cancel guard otherwise reads the surface off the normalized
    /// endpoint label, which is right for every typed route and wrong for a
    /// passthrough route that is not mounted under `/passthrough/`: a
    /// custom `path_prefix` normalizes to `other`, and a HOST-matched route
    /// keeps whatever path the caller sent — `/v1/chat/completions` on a
    /// forward-proxied upstream normalizes to the CHAT surface. The row
    /// would then be filed as an abandoned chat call with no model.
    pub surface: Option<crate::operation::Surface>,
    /// Set by a route that files no usage row at ANY outcome but shares a
    /// normalized endpoint label with a metering sibling — the A2A agent
    /// card, which normalizes to `/a2a` like the calls do. The guard has
    /// only the label, so the route has to say so itself or a cancelled
    /// discovery fetch is filed as an agent call.
    pub unmetered: bool,
    /// The authenticated `api_key` row's id. Empty on an unauthenticated
    /// path, which the cancel emitter treats as "nothing to attribute".
    pub api_key_id: String,
    /// The Model uuid of the entry the caller addressed — but only when
    /// that entry is itself dispatchable. A routing / ensemble / semantic
    /// entry leaves this empty: its id prices nothing, and writing a group
    /// into `model_id` is the AIBP-Cloud#790 bug in reverse.
    pub entry_model_id: String,
    /// The attempt begun and not yet settled, if the cancel landed inside
    /// one.
    pub in_flight: Option<InFlightAttempt>,
    /// The winning attempt, once it settled. See [`SettledWinner`].
    pub won: Option<SettledWinner>,
    /// The Model uuid of the last target that SETTLED, win or lose.
    ///
    /// Covers the gap `won` does not: a cancel during the retry backoff
    /// between two FAILED attempts. A target had been selected — the
    /// access-log line names it — so the event must too, or a routing
    /// request reports a row naming no target at all, which is the thing
    /// this whole path exists to remove. Only the identity is carried:
    /// repeating that attempt's index would put two rows of one request
    /// under the same `attempt_index`, since the guard emits its event.
    pub last_settled_model_id: String,
    /// Attempts that settled as failures. On the cancel path these never
    /// reach the handler's own `emit_failed_attempts`, so the guard emits
    /// them. A SUCCESSFUL attempt is not kept: its event is built from the
    /// response the handler was still processing, of which the attempt
    /// record holds nothing, so there would be nothing to bill it with —
    /// and skipping it also keeps the happy path allocation-free here.
    pub failed_attempts: Vec<AttemptRecord>,
    /// Whether a usage event has already been emitted for this request, and
    /// whether one of them was the terminal one.
    ///
    /// Two windows write it. On the head phase it is microseconds wide —
    /// between an emission and the middleware advancing the guard past it.
    /// On the body phase it is the whole interlock: the body is dropped
    /// inside this cell's scope ([`sync_scope`]), so a family whose stream
    /// emitter fires there says so here. Either way a second, contradicting
    /// set of rows for one request is worse than the row the cancel path
    /// would have added, so the guard defers to whatever was written.
    pub emitted_any: bool,
    pub emitted_terminal: bool,
    /// One past the highest `attempt_index` this request has emitted, `0`
    /// before its first event. See [`next_attempt_index`].
    pub next_attempt_index: u32,
    /// An ensemble's returned sub-calls, while no exit of the request's own
    /// has settled them. See [`crate::chat::PendingEnsemble`].
    pub ensemble: Option<crate::chat::PendingEnsemble>,
}

/// A streamed response's access-log line, parked by its handler until the
/// request has an outcome to report.
///
/// A streaming handler returns the moment the response HEAD exists — before
/// a single frame has been polled, and often minutes before the request
/// ends. Writing the line there is what made a stream the caller abandoned
/// log `200` beside its own `499` usage event, and left every streamed line
/// without the token counts and `provider_request_id` that arrive with the
/// response (AIBP-Cloud#1571).
///
/// So the handler parks here the fields only it can resolve, and the line
/// is completed beside the request's TERMINAL usage event — from
/// [`crate::usage_attr::emit_usage`], the one point every terminal event of
/// every family passes through — then written with the body sizes once the
/// response body is done with, like every other line ([`emit_access_log`]). That is what makes the two agree on
/// `status_code`, `error_class` and `error` by construction rather than by each
/// family remembering to.
///
/// Taking it out of the cell is also the interlock: whichever completion
/// point gets there first emits, and the rest find nothing. A request can
/// therefore never write two lines, however many of its terminal emitters
/// race (see `crate::GuardPhase`).
pub(crate) struct PendingAccessLog {
    method: String,
    /// Bounded route template, never the caller's raw path (#451).
    path: String,
    provider: String,
    /// The model name the CALLER addressed. The dispatched target is read
    /// off [`Resolved`] at emit time instead, exactly as the handler's own
    /// line reads it through [`AccessLogTarget`].
    model: String,
    api_key_id: String,
    request_id: String,
    served_by_model: String,
    routing_attempt_count: Option<u32>,
    routing_fallback_count: Option<u32>,
    /// The request clock, so the line can report how long the whole request
    /// occupied the gateway — which on a stream is not what the caller
    /// waited for (see `AccessLog::duration`).
    started: Instant,
}

impl PendingAccessLog {
    /// What every family can say: who called, where, and when the request
    /// started. `started` is the REQUEST clock, not the attempt's.
    pub(crate) fn new(
        method: &str,
        path: &str,
        request_id: &str,
        api_key_id: &str,
        started: Instant,
    ) -> Self {
        Self {
            method: method.to_string(),
            path: path.to_string(),
            provider: String::new(),
            model: String::new(),
            api_key_id: api_key_id.to_string(),
            request_id: request_id.to_string(),
            served_by_model: String::new(),
            routing_attempt_count: None,
            routing_fallback_count: None,
            started,
        }
    }

    /// The vendor and the model name the CALLER addressed.
    pub(crate) fn with_model(mut self, provider: &str, model: &str) -> Self {
        self.provider = provider.to_string();
        self.model = model.to_string();
        self
    }

    /// The routing summary, for the families that dispatch through a group.
    /// Same shape their own inline line carries: the winner's display name,
    /// and the two counts, each absent when zero.
    pub(crate) fn with_routing(mut self, routing: &crate::attempt::RoutingTelemetry) -> Self {
        let summary = routing.access_log_summary();
        self.served_by_model = summary.served_by_model.unwrap_or_default().to_string();
        self.routing_attempt_count = summary.attempt_count;
        self.routing_fallback_count = summary.fallback_count;
        self
    }

    /// Complete the line, taking its outcome from the terminal usage event,
    /// and hand it to `cell` to be written once the body sizes are known.
    fn emit(self, cell: &RequestAttribution, target: &Resolved, event: &aibp_obs::UsageEvent) {
        let duration = self.started.elapsed();
        // What the CALLER waited for, taken VERBATIM off the event: the
        // first token forwarded downstream on a stream that delivered one.
        // Not re-derived, and no sentinel handling — the line and the row
        // are one record of one request, so they must not be able to report
        // two different waits, and a sub-millisecond first frame is a real
        // `0` rather than a missing stamp. It reads `0` exactly where the
        // event says the caller received nothing, which the `499` beside it
        // explains. Deliberately NOT the length of the stream, which
        // `duration` is (AIBP-Cloud#1394).
        let latency = Duration::from_millis(u64::from(event.downstream_latency_ms));
        let tokens = LineTokens::of(event);
        let line = aibp_obs::AccessLog {
            method: &self.method,
            path: &self.path,
            status: event.status_code,
            latency,
            duration,
            provider: (!self.provider.is_empty()).then_some(self.provider.as_str()),
            model: (!self.model.is_empty()).then_some(self.model.as_str()),
            upstream_model: (!target.upstream_model.is_empty())
                .then_some(target.upstream_model.as_str()),
            provider_key_id: (!target.provider_key_id.is_empty())
                .then_some(target.provider_key_id.as_str()),
            api_key_id: (!self.api_key_id.is_empty()).then_some(self.api_key_id.as_str()),
            prompt_tokens: tokens.map(|t| t.prompt),
            completion_tokens: tokens.map(|t| t.completion),
            total_tokens: tokens.map(|t| t.total),
            request_id: &self.request_id,
            provider_request_id: (!event.provider_request_id.is_empty())
                .then_some(event.provider_request_id.as_str()),
            served_by_model: (!self.served_by_model.is_empty())
                .then_some(self.served_by_model.as_str()),
            routing_attempt_count: self.routing_attempt_count,
            routing_fallback_count: self.routing_fallback_count,
            error_kind: (!event.error_class.is_empty()).then_some(event.error_class.as_str()),
            error: (!event.error_message.is_empty()).then_some(event.error_message.as_str()),
            mcp: None,
            // Off the EVENT, not the cell: this emitter writes the line
            // beside the row cp-api stores, and the two must not be able to
            // disagree about the same request. Empty means the surface had
            // no cache decision (`/v1/realtime`, a cancel before the gate).
            cache: (!event.cache_status.is_empty()).then(|| aibp_obs::CacheAccessLog {
                status: event.cache_status.as_str(),
                hit_layer: (!event.cache_hit_layer.is_empty())
                    .then_some(event.cache_hit_layer.as_str()),
            }),
            request_body_bytes: None,
            response_body_bytes: None,
        };
        cell.park_access_log(&line, None);
    }
}

/// The token columns of a request's line, read off its terminal usage
/// event. `None` for a token-less outcome, which keeps the columns off the
/// line entirely rather than logging, say, an abandoned stream as a
/// zero-token success — the same rule the line follows for `error_class`
/// and `provider_request_id`.
#[derive(Clone, Copy)]
struct LineTokens {
    prompt: u64,
    completion: u64,
    total: u64,
}

impl LineTokens {
    fn of(event: &aibp_obs::UsageEvent) -> Option<Self> {
        // The gateway's own completion count, as the chat family's inline
        // line and Prometheus report it — not the record's raw one, which
        // may keep an upstream's separately-counted reasoning apart.
        let completion = event.folded_completion_tokens();
        // Cache-inclusive, the way every emitter in this crate computes a
        // request's total: `prompt_tokens` excludes the cache dimensions on
        // the Anthropic-shaped paths, so summing the two visible columns
        // would put a cached request's line an order of magnitude under the
        // row it was emitted beside. Never the event's own `total_tokens`,
        // which is the upstream's raw figure.
        let total = crate::usage_attr::total_tokens_with_cache(
            event.prompt_tokens,
            completion,
            event.cache_creation_tokens,
            event.cache_read_tokens,
        );
        (total > 0).then(|| Self {
            prompt: u64::from(event.prompt_tokens),
            completion: u64::from(completion),
            total,
        })
    }
}

#[derive(Default)]
struct Cell {
    resolved: Resolved,
    cancel: CancelContext,
    /// See [`PendingAccessLog`]. `Some` only between a streaming handler
    /// returning and the request's terminal usage event going out.
    pending_log: Option<PendingAccessLog>,
    /// Parked and completed with `pending_log`; see
    /// [`crate::request_metrics::PendingRequestMetrics`].
    pending_metrics: Option<crate::request_metrics::PendingRequestMetrics>,
    /// See [`note_stream_owns_access_log`].
    stream_owns_log: bool,
    /// See [`RequestAttribution::track`]. `None` on a cell no telemetry
    /// middleware installed — a throwaway [`detached`] one, a unit test —
    /// where a line is written at once because nothing would ever flush it.
    request_span: Option<tracing::Span>,
    /// The response head has been handed to the server.
    head_written: bool,
    /// [`RequestAttribution::finish`] has run: the body sizes are final and
    /// nothing will flush a line parked after this, so it is written at
    /// once.
    finished: bool,
    /// The request's completed access-log line, waiting for the body sizes.
    ready_line: Option<ReadyLine>,
    /// See [`note_e2e_downstream`].
    e2e_labels: Option<(
        Arc<aibp_obs::Metrics>,
        crate::request_metrics::OwnedLatencyLabels,
        Duration,
    )>,
    /// See [`note_terminal_upstream`].
    terminal_upstream: Option<Duration>,
    /// See [`note_e2e_at_body_end`].
    body_end_e2e: Option<(
        Arc<aibp_obs::Metrics>,
        crate::request_metrics::OwnedLatencyLabels,
        Instant,
    )>,
    /// See [`note_semantic_decision`].
    semantic: Option<aibp_obs::SemanticAccessLog>,
    /// See [`note_terminal_event`]: `(status, error_class, error_message)`
    /// of the terminal event, `None` when it named no failure.
    terminal_error: Option<(u16, String, String)>,
    /// The terminal event's `provider_request_id`; see [`note_terminal_event`].
    terminal_provider_request_id: String,
    /// The terminal event's status and token columns; see
    /// [`note_terminal_event`].
    terminal_tokens: Option<(u16, LineTokens)>,
    /// The `upstream` end-to-end observation has been recorded.
    e2e_upstream_recorded: bool,
    /// See [`UpstreamClock`].
    upstream_clock: UpstreamClock,
    /// See [`RequestAttribution::capture_stream_output`].
    stream_output: Option<aibp_obs::OutputCollector>,
    /// A `/v1/responses` result's finish reason, read off what the caller
    /// received: the streamed frames (armed by the telemetry middleware)
    /// or a buffered body ([`note_responses_result`]).
    responses_finish: Option<aibp_obs::ResponsesFinishObserver>,
    responses_finish_value: Option<Option<&'static str>>,
    /// Upstreams were called outside attempt windows (an ensemble's
    /// concurrent members), so neither the wait nor the "latest response"
    /// can be attributed: no overhead is reported, and an attempt without
    /// headers of its own takes none.
    upstream_unmeasured: bool,
    /// An attempt has settled through the routing telemetry, which stores
    /// its headers under its index; from then on the "latest response"
    /// fallback belongs to nobody.
    attempts_settled: bool,
    /// What each settled attempt's upstream response left, by attempt
    /// index, until that attempt's usage event takes it.
    attempt_responses: std::collections::BTreeMap<u32, aibp_gateway::UpstreamResponseCapture>,
}

/// How long this request has spent waiting on an upstream, measured from
/// monotonic timestamps — the subtrahend of `UsageEvent::gateway_overhead_ms`.
///
/// An attempt's wait opens when it is dispatched and closes when it settles.
/// A WINNING attempt that streams is settled at its response head, before
/// the frame the caller's first token rides in, so its contribution is
/// replaced by the wait to its first streamed frame once that arrives; a
/// buffered winner keeps its whole duration. Nothing between attempts —
/// the retry backoff, guardrail calls, hold-back — is ever inside a window.
#[derive(Default)]
struct UpstreamClock {
    settled: Duration,
    open: Option<Instant>,
    /// The winner's dispatch instant and what its settle added, until the
    /// first streamed frame replaces it.
    winner: Option<(Instant, Duration)>,
}

impl UpstreamClock {
    fn begin(&mut self, now: Instant) {
        self.settle(now, false);
        self.open = Some(now);
    }

    fn settle(&mut self, now: Instant, success: bool) {
        if let Some(started) = self.open.take() {
            let waited = now.saturating_duration_since(started);
            self.settled += waited;
            if success {
                self.winner = Some((started, waited));
            }
        }
    }

    fn first_frame(&mut self, now: Instant) {
        if let Some(started) = self.open.take() {
            self.settled += now.saturating_duration_since(started);
        } else if let Some((started, added)) = self.winner.take() {
            self.settled =
                self.settled.saturating_sub(added) + now.saturating_duration_since(started);
        }
    }

    fn total(&self, now: Instant) -> Duration {
        self.settled
            + self.open.map_or(Duration::ZERO, |started| {
                now.saturating_duration_since(started)
            })
    }
}

impl Cell {
    /// Complete the request's line from the terminal usage event with what
    /// its writer did not have in hand: the failure, for the families that
