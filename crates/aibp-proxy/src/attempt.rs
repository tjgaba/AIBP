//! Per-attempt routing telemetry shared by the Model-Group dispatch
//! endpoints (#655).
//!
//! Each upstream attempt — the initial try, a same-target retry, or a
//! fallback to a different target — becomes its own `UsageEvent`. Failed
//! attempts carry zero tokens + error info; the winning attempt carries
//! the real tokens/cost. All attempts of one request share `request_id`
//! (the trace/group key) and are ordered by `index` — each attempt
//! is its own per-call log event.
//!
//! The type lives in its own module so `/v1/chat/completions`,
//! `/v1/messages`, and `/v1/responses` cannot drift apart on how they
//! classify and emit attempts.
//!
//! [`RoutingTelemetry::record`] is the single place an attempt is
//! recorded, and therefore the single place the per-attempt METRICS are
//! emitted — the `aibp_deployment_*` and `aibp_routing_*_fallbacks_total`
//! families. Read them together with the request families rather than
//! against them: `aibp_proxy_requests_total` samples once per client
//! request with the status the caller saw, so a request whose first
//! target 502'd and whose fallback succeeded is one `status="200"` sample
//! there, one failure here, and two rows in the usage log.

use std::time::Instant;

use aibp_gateway::BridgeError;
use aibp_obs::RequestOutcome;

use crate::error::ProxyError;

/// One recorded upstream attempt. See module docs.
#[derive(Clone)]
pub(crate) struct AttemptRecord {
    /// 0-based attempt index within the request.
    pub index: u32,
    /// `"initial"` (first try of the first target), `"retry"` (same
    /// target after a retryable failure), or `"fallback"` (a different
    /// target than the previous attempt).
    pub kind: &'static str,
    /// Routing target display name. Empty for direct (non-routing)
    /// models, where `model_id` already identifies the single model.
    pub target_model: String,
    /// UUID of the concrete Model row this attempt dispatched to. For a
    /// direct (non-routing) request this equals the requested entry's
    /// id. Feeds the emitted event's `model_id` so pricing resolves
    /// against the TARGET, not the group (AIBP-Cloud#790) — group ids
    /// have no pricing rows.
    pub target_model_id: String,
    /// Resolved ProviderKey UUID for this attempt's target — feeds the
    /// per-PK attribution tags on the emitted event. Empty when unknown.
    pub provider_key_id: String,
    /// This attempt's status (mapped upstream status / timeout on
    /// failure, 200 on success).
    pub status: u16,
    pub success: bool,
    /// Bounded error class (`routing_error_class`); empty on success.
    pub error_class: String,
    /// Short error message (length-capped); empty on success.
    pub error_message: String,
    /// This attempt's own wall-clock duration in ms.
    pub latency_ms: u32,
    /// Whether this attempt actually reached the upstream.
    ///
    /// False for an attempt the target's own rate-limit layers refused
    /// before dispatch, and equally for one the bridge rejected while still
    /// assembling the request — an unusable `api_key`, a missing
    /// `model_name`/`api_base`, a body that would not serialize (see
    /// [`BridgeError::reached_upstream`] and `attempt_reached_upstream`,
    /// which decide this per error variant). Neither produced an upstream
    /// response, so both stay out of the `aibp_deployment_*_responses_total`
    /// families an operator reads as upstream health; counting them there
    /// reports our own misconfiguration as provider degradation. Such an
    /// attempt is still real everywhere else — the per-attempt usage event,
    /// and the initial/retry/fallback classification the next attempt is
    /// measured against.
    pub dispatched: bool,
}

/// Per-attempt telemetry accumulated while serving one request. Direct
/// (non-routing) models record a single attempt with `target_model`
/// empty; routing groups record one entry per try.
#[derive(Clone, Default)]
pub(crate) struct RoutingTelemetry {
    pub attempts: Vec<AttemptRecord>,
    /// Display name of the most recently attempted target — drives the
    /// initial/retry/fallback classification in [`Self::begin_attempt`].
    last_target: Option<String>,
    /// What the CALLER asked for — the Model-Group name for a routed
    /// request. Labels the fallback counters, which answer "how often did
    /// THIS group have to fall back", so the group is the useful key and
    /// the target it moved to is the second label.
    requested_model: String,
    /// The request's trace bundle (AIBP-Cloud#1279). [`Self::begin_attempt`]
    /// and [`Self::record`] stamp each attempt's span start/end into it —
    /// the same chokepoints the per-attempt metrics use, so a dispatch
    /// path cannot record an attempt without its span boundaries.
    trace: Option<std::sync::Arc<aibp_obs::RequestTraceBundle>>,
}

/// The target of an attempt about to be dispatched, as
/// [`RoutingTelemetry::begin_attempt`] needs to describe it.
#[derive(Clone, Copy)]
pub(crate) struct AttemptTarget<'a> {
    /// The target Model's configured name. Drives the
    /// initial/retry/fallback classification, so it is the real name even
    /// for a direct model — unlike `target_model` below.
    pub display_name: &'a str,
    /// What [`AttemptRecord::target_model`] will carry: the routing target
    /// display name, or empty for a direct model, where `model_id` already
    /// identifies the single model.
    pub target_model: &'a str,
    /// What [`AttemptRecord::target_model_id`] will carry.
    pub model_id: &'a str,
}

impl RoutingTelemetry {
    /// Start a request's telemetry knowing what the caller asked for.
    /// Use in place of `default()` on the dispatch loops so the fallback
    /// counters have a group to file under.
    pub fn for_request(requested_model: &str) -> Self {
        Self {
            requested_model: requested_model.to_string(),
            ..Self::default()
        }
    }

    /// Attach the request's trace bundle so attempt boundaries land on it.
    pub fn with_trace(
        mut self,
        trace: Option<std::sync::Arc<aibp_obs::RequestTraceBundle>>,
    ) -> Self {
        self.trace = trace;
        self
    }

    /// Record one resolved attempt: emit its per-attempt metrics, then
    /// keep the record for the per-attempt usage events.
    ///
    /// THE chokepoint for everything counted per attempt. Handlers call
    /// this instead of pushing onto `attempts` directly, so a new dispatch
    /// path cannot land recording usage events but no metrics — which is
    /// exactly how `aibp_deployment_*` and `aibp_routing_*_fallbacks_total`
    /// shipped as never-emitted series (AIBP-Cloud#1299): the emit
    /// functions existed on `Metrics` from the start and simply had no
    /// caller.
    pub fn record(&mut self, state: &crate::state::ProxyState, rec: AttemptRecord) {
        if rec.dispatched {
            Self::record_deployment(state, &rec.target_model_id, rec.status);
        }
        if rec.kind == "fallback" {
            state.metrics.record_routing_fallback(
                rec.success,
                &self.requested_model,
                &rec.target_model,
            );
        }
        // The attempt settled — stamp its span end (AIBP-Cloud#1279). For
        // a streaming winner this is commit time; the terminal emission
        // extends it to the measured stream end.
        if let Some(trace) = &self.trace {
            trace.end_attempt(rec.index);
        }
        // …and hand the settled record to the attribution cell, so a cancel
        // arriving later still emits the attempts that already failed
        // (AIBP-Cloud#1571). The handler's own `emit_failed_attempts` runs
        // only when the handler runs; exactly one of the two ever fires.
        crate::attribution::note_attempt_settled(&rec);
        self.attempts.push(rec);
    }

    /// The `aibp_deployment_*` half of [`Self::record`], for the surfaces
    /// that call one direct model outside a routing loop and so keep no
    /// attempt list (`/v1/realtime`, the jobs routes, the video follow-up
    /// routes). Call it once per upstream call that was dispatched, with the
    /// status the upstream answered or the error's status.
    pub fn record_deployment(state: &crate::state::ProxyState, model_id: &str, status: u16) {
        state
            .runtime_status
            .record_deployment_attempt(model_id, RequestOutcome::from_status(status));
    }

    /// Classify the next attempt against `target.display_name` and advance
    /// the last-target tracker. Returns `(index, kind)` to stamp onto the
    /// `AttemptRecord` the caller pushes once the attempt resolves. Call
    /// once per attempt, before dispatch.
    ///
    /// Takes the whole target rather than just its name because this is
    /// also where the attempt is published to the request's attribution
    /// cell (AIBP-Cloud#1571): a caller that hangs up mid-attempt is
    /// served entirely from `Drop`, and the guard can only name the target
    /// it was waiting on if the target was recorded BEFORE the dispatch it
    /// may never come back from.
    pub fn begin_attempt(&mut self, target: AttemptTarget<'_>) -> (u32, &'static str) {
        let index = self.attempts.len() as u32;
        let kind = if self.attempts.is_empty() {
            "initial"
        } else if self.last_target.as_deref() != Some(target.display_name) {
            "fallback"
        } else {
            "retry"
        };
        self.last_target = Some(target.display_name.to_string());
        // Mint the attempt's span id and stamp its start at the real
        // dispatch boundary (AIBP-Cloud#1279).
        if let Some(trace) = &self.trace {
            trace.start_attempt(index);
        }
        crate::attribution::note_attempt_started(crate::attribution::InFlightAttempt {
            index,
            kind,
            target_model: target.target_model.to_string(),
            model_id: target.model_id.to_string(),
        });
        (index, kind)
    }

    pub fn attempt_count(&self) -> u32 {
        self.attempts.len() as u32
    }

    /// Number of attempts that moved to a different target than the
    /// previous one. Drives the access log's `routing_fallback_count`.
    pub fn fallback_count(&self) -> u32 {
        self.attempts
            .iter()
