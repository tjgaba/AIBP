//! Per-virtual-model routing state + target selection.
//!
//! When a request lands on a Model with `routing` configured, the proxy
//! asks the [`RoutingRegistry`] for an iterator of underlying target
//! Model names in attempt-order. The registry owns the per-virtual-
//! model state (smooth-WRR counters, consistent-hash rings); selection
//! itself is pure given that state.
//!
//! Targets partition into **priority tiers** first (`priority`, higher
//! value preferred, APISIX-style — each tier gets its own balancing
//! state, mirroring APISIX's per-priority pickers): the strategy orders
//! targets within each tier, tiers concatenate best-first, and a lower
//! tier is only reached after every higher-tier target failed or was
//! filtered as unavailable.
//!
//! Positional strategies pick a starting target per tier, then walk
//! forward on failure:
//! - **failover**: always start at the tier's first target, walk forward.
//! - **round_robin**: smooth weighted round-robin over target `weight`s
//!   (equal weights degrade to a plain cycle).
//! - **consistent_hash**: ketama-style hashing of the request's hash key
//!   (the `hash_on` chain) over the tier's ring; the walk follows the
//!   ring, so a failed target's keys spread to their ring successors and
//!   every other key keeps its mapping.
//!
//! Metric-ordered strategies rank targets by a runtime signal within each
//! tier (attempted best-first, then falling forward). They can't be ordered
//! from `pick_targets` because the ranking key lives on the resolved target
//! Models / runtime state, so `resolve_attempt_models` ranks them instead:
//! - **least_cost**: cheapest target first, by combined input+output per-1K
//!   price; targets without a `cost` rank last.
//! - **least_latency**: fastest target first, by an EWMA of observed upstream
//!   latency; targets with no samples yet rank first (probe, then exploit).
//! - **least_busy**: least-loaded target first, by in-flight requests
//!   divided by target `weight` (the APISIX least_conn score).

use aibp_core::models::{LivePricingIndex, PricingIndex};
use aibp_core::{
    AibpSnapshot, HashOnType, Model, Routing, RoutingStrategy, RoutingTarget,
    WhenAllUnavailablePolicy,
};
use aibp_gateway::BridgeError;
use axum::http::HeaderMap;
use dashmap::DashMap;
use rand::Rng;
use std::sync::Mutex;
use std::time::Duration;

use crate::error::ProxyError;

/// Default Retry-After (in seconds) returned to the client when every
/// candidate is background-unhealthy and no cooldown timer is available
/// to derive a more precise hint. Operators tune per-model cooldown
/// TTLs via `cooldown.default_seconds`; this is only the all-unhealthy
/// fallback for the `when_all_unavailable: fail` path.
const FALLBACK_ALL_UNHEALTHY_RETRY_AFTER: Duration = Duration::from_secs(30);

/// Whether a Bridge error is retryable at all, optionally treating 429
/// as retryable. Non-429 4xx is the caller's mistake — retrying won't
/// help and may amplify damage. An undecodable 2xx body was already
/// served. Everything else (5xx, timeout, transport, config, stream
/// abort) gets the retry/failover path.
///
/// `fallback_on_statuses` (AIBP-Cloud#1012) is the routing model's
/// explicit opt-in list for providers that use 4xx codes for transient
/// conditions (overload, queue full, quota): a status in the list is
/// retryable regardless of the default classification. Empty by default,
/// which preserves the historical behavior exactly.
pub fn is_retryable(err: &BridgeError, retry_on_429: bool, fallback_on_statuses: &[u16]) -> bool {
    match err {
        BridgeError::UpstreamStatus { status, .. } => {
            if fallback_on_statuses.contains(status) {
                return true;
            }
            if *status == 429 {
                return retry_on_429;
            }
            !(400..500).contains(status)
        }
        // An in-band stream error with an embedded status follows the
        // same status rules as an HTTP status error (LiteLLM applies
        // its non-429-4xx filter to in-body stream errors identically).
        // Without a status the provider reported an unspecified stream
        // fault — transient by assumption, like Transport.
        BridgeError::UpstreamInBand { status, .. } => match status {
            Some(s) => {
                if fallback_on_statuses.contains(s) {
                    return true;
                }
                if *s == 429 {
                    return retry_on_429;
                }
                !(400..500).contains(s)
            }
            None => true,
        },
        // Customer-fixable config / credentials (#367) is the caller's
        // mistake — retrying or failing over won't help, same as a
        // non-429 4xx.
        BridgeError::InvalidUpstreamConfig(_)
        | BridgeError::InvalidRequest(_)
        | BridgeError::RequestTooLarge { .. }
        | BridgeError::InvalidUpstreamCredentials(_) => false,
        // A capability the adapter simply does not implement. Static per
        // adapter, so the same call answers the same way every time and a
        // retry can only add latency to a refusal the caller is going to
        // get anyway. Spelled as `Config` before #1093, which made it
        // retryable and burned the whole budget before the 501 surfaced.
        //
        // The three routes that can raise it — `/v1/completions`,
        // `/v1/embeddings`, `/v1/images/generations` — answer it with a
        // 501 naming the unsupported capability, so a Model Group stops on
        // it rather than failing over (`dispatch_with_failover`), the same
        // as on any other non-retryable refusal.
        BridgeError::UnsupportedCapability(_) => false,
        // The upstream answered 2xx and the gateway could not read the
        // body: the call was served — and billed — already, so another
        // attempt would run (and charge for) the same request again.
        BridgeError::UpstreamDecode(_) => false,
        BridgeError::Timeout { .. }
        | BridgeError::TokenExchangeDecode(_)
        | BridgeError::Transport(_)
        | BridgeError::Config(_)
        | BridgeError::StreamAborted => true,
    }
}

/// One WARN per failed routing-target attempt, naming the target, the
/// error, whether the loop will move on, and the `fallback_on_statuses`
/// list that answer was computed against.
///
/// Kept in one place because the endpoint family had already drifted:
/// `/v1/chat/completions` wrote this line on both its branches while
/// `/v1/messages`, `/v1/responses` and `/v1/messages/count_tokens`
/// emitted nothing at all on a failed attempt, at any level.
///
/// The status list is on the line because the retry/failover decision is
/// not reconstructable without it. A group configured to fail over on an
/// upstream 400, whose projected snapshot never carried the list, refuses
/// to fail over and leaves exactly the trace a group with one reachable
/// candidate leaves — one attempt, error class `upstream_status`
/// (AIBP-Cloud#1499).
///
/// `request_id` is a field of the line itself, not only of the enclosing
/// `request` span: that span is INFO-level, so at `log_level=warn` it is
/// disabled and this line would otherwise carry no way back to the request
/// (AIBP-Cloud#1136).
pub(crate) fn log_attempt_failure(
    request_id: &str,
    target_model: &str,
    attempt_number: usize,
    err: &dyn std::fmt::Display,
    retryable: bool,
    fallback_on_statuses: &[u16],
) {
    tracing::warn!(
        request_id = %request_id,
        target_model = %target_model,
        target_attempt = attempt_number,
        error = %err,
        retryable,
        ?fallback_on_statuses,
        "routing target attempt failed",
    );
}

/// Base delay before the first same-target retry. Each subsequent retry
/// doubles it, capped at [`RETRY_BACKOFF_MAX_MS`].
const RETRY_BACKOFF_BASE_MS: u64 = 250;
/// Ceiling for the exponential term — bounds the worst-case added latency.
const RETRY_BACKOFF_MAX_MS: u64 = 2_000;
/// Additive jitter ceiling, sampled uniformly in `[0, this]` and added on
/// top of the exponential term.
const RETRY_BACKOFF_JITTER_MS: u64 = 250;

/// Longest upstream-supplied `Retry-After` we are willing to sit on before
/// falling back to our own exponential term. LiteLLM honours anything up to
/// 60s (`_calculate_retry_after`); an inline proxy cannot — the wait burns
/// the caller's own latency budget, and a 45s hold reads as a hang to the
/// client. Same reason the exponential bounds below are tightened relative
/// to LiteLLM's library defaults.
const RETRY_AFTER_HONOR_MAX_MS: u64 = 5_000;

/// Backoff before retrying the **same** target, for 1-based retry number
/// `retry` (`retry == 0` → no wait).
///
/// When the upstream told us how long to wait (`Retry-After`, typically on
/// a 429) and the hint is within [`RETRY_AFTER_HONOR_MAX_MS`], we do what
/// it says — a provider's own quota window beats a guess. Otherwise:
/// exponential term `base * 2^(retry-1)` capped at [`RETRY_BACKOFF_MAX_MS`].
/// Either way uniform additive jitter in `[0, RETRY_BACKOFF_JITTER_MS]` is
/// added, so a fleet retrying off the same upstream fault does not
/// synchronise.
///
/// Same strategy as LiteLLM's router (`_calculate_retry_after`: honour a
/// sane `Retry-After`, else capped exponential floor + additive jitter —
/// not full-jitter-to-zero, so a struggling upstream always gets a real
/// pause), with bounds tightened from LiteLLM's library defaults (0.5s base
/// / 8s cap / 60s `Retry-After` ceiling) to suit an inline proxy where the
/// retry runs inside a single request's latency budget. Cross-target
/// fallover is deliberately NOT backed off — a different, presumably
/// healthy target should be tried immediately (LiteLLM's healthy-deployment
/// fast-path).
pub fn retry_backoff(retry: u32, retry_after: Option<Duration>) -> Duration {
    if retry == 0 {
        return Duration::ZERO;
    }
    let jitter = rand::thread_rng().gen_range(0..=RETRY_BACKOFF_JITTER_MS);
    if let Some(hint) = retry_after {
        let hint_ms = hint.as_millis().min(u64::MAX as u128) as u64;
        if hint_ms > 0 && hint_ms <= RETRY_AFTER_HONOR_MAX_MS {
            return Duration::from_millis(hint_ms + jitter);
        }
    }
    let exp = RETRY_BACKOFF_BASE_MS.saturating_mul(1u64 << (retry - 1).min(20));
    let base = exp.min(RETRY_BACKOFF_MAX_MS);
    Duration::from_millis(base + jitter)
}

/// The `Retry-After` hint an upstream attached to this failure, if any.
/// Only [`BridgeError::UpstreamStatus`] carries one (parsed by
/// `aibp_gateway::parse_retry_after`); transport faults and timeouts have
/// nothing to report.
pub fn retry_after_hint(err: &BridgeError) -> Option<Duration> {
    match err {
        BridgeError::UpstreamStatus { retry_after, .. } => *retry_after,
        _ => None,
    }
}

/// Retry budget for one dispatch target, resolved across the three levels
/// an operator can set it at.
///
/// `target.retries` (this model's own budget) wins, then the group's
/// `routing.retries` (the historical knob, now a group-wide default), then
/// the deployment-wide `upstream.retries` from the DP config.
///
/// Per-target beats per-group because a routing target *is* a Model: "how
/// many times may this upstream be re-hit" is a property of that upstream,
/// and target A tolerating three retries says nothing about target B. A
/// direct (non-group) model has no `group`, which is exactly why it used to
/// end up with a hardcoded zero — the knob only ever existed on the group.
///
/// `has_fallback_targets` says whether another candidate target is still
/// queued behind this one. It only gates the DEPLOYMENT DEFAULT: when the
/// operator configured nothing and a fallback is available, prefer failing
/// over to grinding the same failing upstream. An explicitly configured
/// budget — at either level, including `0` — is always honoured as written.
///
/// That distinction is what keeps the default from silently degrading
/// `timeout`-driven fail-over (#554): a two-target group whose first target
/// times out should move on after one timeout, not after three. It also
/// tracks what LiteLLM actually does, which is easy to misread. Its
/// `num_retries` does not re-hit one deployment — each retry re-enters
/// deployment selection, and the failed deployment has meanwhile been
/// cooled down, so a retry inside a multi-deployment group lands on a
/// DIFFERENT deployment. Same-target grinding is what LiteLLM does only
/// when a group holds a single deployment, which is exactly the case this
/// keeps the default for.
pub fn effective_retries(
    target: &aibp_core::Model,
    group_retries: Option<u32>,
    deployment_default: u32,
    has_fallback_targets: bool,
) -> RetryBudget {
    if let Some(explicit) = target.retries.or(group_retries) {
        return RetryBudget {
            attempts: explicit as usize,
            configured: true,
        };
    }
    RetryBudget {
        attempts: if has_fallback_targets {
            0
        } else {
            deployment_default as usize
        },
        configured: false,
    }
}

/// The group-level slot of the member → group → deployment-default
/// retries chain, resolved from the caller-addressed parent entry:
/// `routing.retries` for a Model Group, the parent's own top-level
/// `retries` otherwise — a semantic router has no `routing` block, so
/// its group level lives on the Model itself (the same place a routing
/// group keeps its group-level `timeout`).
pub fn group_retries_of(parent: &aibp_core::Model) -> Option<u32> {
    match parent.routing.as_ref() {
        // A Model Group's group slot is `routing.retries` alone — a
        // stray top-level `retries` on the group Model stays inert
        // (the schema-convergence work forbids that shape outright).
        Some(routing) => routing.retries,
        None => parent.retries,
    }
}

/// How many same-target retries this dispatch may spend, and whether the
/// operator asked for them.
#[derive(Debug, Clone, Copy)]
pub struct RetryBudget {
    /// Retries after the initial attempt.
    pub attempts: usize,
    /// True when the number came from `Model.retries` or `routing.retries`
    /// rather than from the deployment default.
    configured: bool,
}

impl RetryBudget {
    /// Whether `err` is allowed to spend this budget.
    ///
    /// A budget the operator never configured does not retry timeouts. A
    /// `timeout` is an explicit "stop waiting on this upstream" threshold,
    /// so spending an unasked-for budget on it triples the very wait the
    /// operator bounded — and an upstream that just burned the full budget
    /// will most likely burn it again. Transport faults and 5xx are the
    /// opposite: they fail fast and are often momentary, which is exactly
    /// what a retry is for.
    ///
    /// An explicitly configured budget retries everything retryable,
    /// timeouts included — the operator asked for it by name.
    ///
    /// Timeouts remain retryable for FAIL-OVER purposes either way
    /// (`is_retryable`); this only governs re-hitting the same target.
    pub fn covers(&self, err: &BridgeError) -> bool {
        self.configured || !matches!(err, BridgeError::Timeout { .. })
    }
}

/// Request/stream deadlines for one dispatch target, resolved across the
/// same levels as [`effective_retries`]: the target model, then its group,
/// then the deployment-wide `upstream.timeout_ms` /
/// `upstream.stream_timeout_ms` defaults from the DP config.
#[derive(Debug, Clone, Copy)]
pub struct TimeoutBudget {
    /// End-to-end deadline for a non-streaming call. `None` = unbounded.
    pub request: Option<std::time::Duration>,
    /// Streaming budget: bounds the connect phase and the gap between
    /// chunks. `None` = unbounded.
    pub stream: Option<std::time::Duration>,
    /// True when `stream` came from the target/group resources rather than
    /// the deployment defaults. Gates the pre-200 first-chunk peek: an
    /// operator who configured a streaming budget on the resource asked
    /// for slow-first-token FAILOVER (#554), which requires withholding
    /// the 200 until the first chunk arrives. The deployment default must
    /// NOT do that — it is a backstop, and withholding headers for its
    /// (long) duration would also silence the SSE heartbeats that exist
    /// precisely to cover a slow first token (AIBP-Cloud#1126). With the
    /// default budget, a first-chunk stall surfaces as an in-band timeout
    /// after the 200 instead of failing over. Same shape as
    /// [`RetryBudget::covers`]: explicit config opts into the sharper
    /// behaviour, the deployment default stays conservative.
    pub stream_configured: bool,
}

/// Deployment-wide timeout defaults (`upstream.timeout_ms` /
/// `upstream.stream_timeout_ms`) with the `0` = "no default" sentinel
/// already folded to `None`.
#[derive(Debug, Clone, Copy)]
pub struct TimeoutDefaults {
    pub request: Option<std::time::Duration>,
    pub stream: Option<std::time::Duration>,
}

impl Default for TimeoutDefaults {
    /// Mirrors `UpstreamConfig::default()` so an embedded ProxyState built
    /// without config wiring behaves like a default deployment.
    fn default() -> Self {
        Self {
            request: Some(std::time::Duration::from_millis(
                aibp_core::config::DEFAULT_UPSTREAM_TIMEOUT_MS,
            )),
            stream: None,
        }
    }
}

/// Resolve the request/stream deadlines for one dispatch target.
///
/// `timeout` resolves model → group → deployment default, first level that
/// says anything wins. An explicit `0` at model or group level resolves to
/// "no deadline" and STOPS the chain — that is how an operator opts a
/// long-running model out of the deployment backstop.
///
/// The streaming budget resolves the RESOURCE levels first — the model /
/// group `stream_timeout` (`0` defers, its historical semantics), then the
/// resource-resolved `timeout` — and only then the deployment defaults,
/// `stream_timeout_ms` falling back to `timeout_ms`. Within that, the
/// dedicated stream knob outranks the generic one at EVERY level: a
/// group's `stream_timeout` beats a member's `timeout` for streams, and
/// supplies a budget even to a member whose `timeout: 0` opted out of the
/// request deadline. (A model with only `timeout` still gets that value
/// as its streaming budget, and its `timeout: 0` still opts the stream
/// out, whenever no resource-level `stream_timeout` exists.) This is the
/// LiteLLM router's shape: the `stream_timeout` chain is exhausted before
/// the non-stream `timeout` chain is consulted at all.
pub fn effective_timeouts(
    target: &Model,
    group: Option<&Model>,
    defaults: TimeoutDefaults,
) -> TimeoutBudget {
    let request_level = target
        .request_timeout_level()
        .or_else(|| group.and_then(|g| g.request_timeout_level()));
    let request = request_level.unwrap_or(defaults.request);
    let resource_stream = target
        .stream_read_timeout()
        .or_else(|| group.and_then(|g| g.stream_read_timeout()));
    let (stream, stream_configured) = if let Some(d) = resource_stream {
        (Some(d), true)
    } else if let Some(r) = request_level {
        (r, r.is_some())
    } else {
        (defaults.stream.or(defaults.request), false)
    };
    TimeoutBudget {
        request,
        stream,
        stream_configured,
    }
}

/// Drive one single-model upstream call under that model's retry budget.
///
/// For a caller-addressed Model use [`dispatch_with_failover`] instead —
/// it walks a Model Group's targets. This is for the callers that already
/// hold ONE concrete model: an ensemble member, a passthrough route.
///
/// `retry_on_429` / `fallback_on_statuses` are group-level knobs, so the
/// default classification applies: 5xx, timeout, transport, decode and
/// stream-abort retry; every 4xx (429 included) is returned as-is.
pub(crate) async fn retrying_dispatch<F, Fut, T>(
    state: &crate::ProxyState,
    model: &aibp_core::Model,
    endpoint: &'static str,
    call: F,
) -> Result<T, BridgeError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, BridgeError>>,
{
    retrying_dispatch_gated(state, model, endpoint, |_| true, call).await
}

/// [`retrying_dispatch`] with a caller-supplied `permit` predicate that can
/// veto spending the budget on a particular failure.
///
/// Exists for the two endpoints that replay requests they did not author —
/// passthrough and /v1/videos — where a retry can re-execute a
/// **non-idempotent upstream write**. The dangerous case is a failure
/// AFTER the upstream returned its status: the operation committed, only
/// the response body was lost, and a retry duplicates it (a second file
/// upload, a second paid video task whose id the caller never saw). Those
/// callers veto `UpstreamDecode` for non-idempotent methods. Send-phase
/// transport failures stay retryable — whether the request reached the
/// upstream is unknowable there, and the OpenAI SDK / LiteLLM router both
/// accept that ambiguity and retry POSTs on connection errors.
///
/// The first-class endpoints don't need a veto: their POST bodies are
/// generation requests the gateway itself authored, where a replay is the
/// documented cost of retrying (same as every provider SDK).
pub(crate) async fn retrying_dispatch_gated<P, F, Fut, T>(
    state: &crate::ProxyState,
    model: &aibp_core::Model,
    endpoint: &'static str,
    permit: P,
    mut call: F,
) -> Result<T, BridgeError>
where
    P: Fn(&BridgeError) -> bool,
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, BridgeError>>,
{
    let budget = effective_retries(model, None, state.default_retries, false);
    let mut last_err: Option<BridgeError> = None;
    for attempt_idx in 0..=budget.attempts {
        if attempt_idx > 0 {
            let hint = last_err.as_ref().and_then(retry_after_hint);
            let backoff = retry_backoff(attempt_idx as u32, hint);
            tracing::debug!(
                endpoint,
                model = %model.display_name,
                next_attempt = attempt_idx + 1,
                backoff_ms = backoff.as_millis() as u64,
                "backing off before retry",
            );
            tokio::time::sleep(backoff).await;
        }
        match call().await {
            Ok(v) => return Ok(v),
            Err(e) => {
                if !is_retryable(&e, false, &[]) || !budget.covers(&e) || !permit(&e) {
                    return Err(e);
                }
                tracing::warn!(
                    endpoint,
                    model = %model.display_name,
                    attempt = attempt_idx + 1,
                    max_attempts = budget.attempts + 1,
                    error = %e,
                    "retryable upstream failure",
                );
                last_err = Some(e);
            }
        }
    }
    // Unreachable with `last_err == None`: the loop body either returns or
    // stores an error, and it runs at least once.
    Err(last_err.unwrap_or_else(|| BridgeError::Config("retry loop produced no error".into())))
}

/// What [`dispatch_with_failover`] hands back on success: the call's own
/// value, the concrete target that produced it, when that attempt began,
/// and that target's model-layer rate-limit reservation (`None` for a
/// direct model), which the caller merges into its request reservation
/// before committing tokens so the member's TPM/TPD is billed too
/// (AIBP-Cloud#1087).
pub(crate) struct Dispatched<T> {
    pub value: T,
    pub target: AttemptModel,
    /// Start of the attempt that produced `value` — what a relayed
    /// response's end-of-stream usage event measures its latency from, so
    /// the failed attempts before it are not counted twice.
    pub attempt_started: std::time::Instant,
    pub member_reservation: Option<aibp_ratelimit::MultiReservation>,
    /// The target's `least_busy` in-flight count, raised for the winning
    /// attempt. A buffered response is complete once `value` exists, so
    /// dropping it with the rest is right; a relayed stream moves it into
    /// its body so the target counts as busy until the relay ends.
    pub in_flight: crate::health::InFlightGuard,
}

/// The caller-addressed model as a refusal names it, with the dispatched
/// row added whenever its name differs (a Model Group member, or the
/// wildcard row serving an alias), so a group holding a target the endpoint
/// cannot serve says which one.
pub(crate) fn refused_model_label(addressed: &str, target: &aibp_core::Model) -> String {
    if target.display_name == addressed {
        format!("model `{addressed}`")
    } else {
        format!("model `{addressed}` (target `{}`)", target.display_name)
    }
}

/// Dispatch a single-shot (non-streaming-relay) request to the Model the
/// caller addressed: a direct model is its own only target, a Model Group
/// walks its `routing.targets` exactly as `/v1/chat/completions` does
/// (strategy order, health/cooldown filter, per-target client-IP allowlist,
/// per-target model rate-limit layers), with same-target retries before
/// failing over.
///
/// `call` performs ONE attempt against the target it is handed, with that
/// target's resolved deadlines. It must build all the per-target state it
/// needs (provider key, upstream model id, request body rewrite) from
/// the target, never from the caller-addressed entry — a group has no
/// provider. Only a retryable `ProxyError::Bridge` moves on; any other error
/// (a config gap, a 4xx) is returned as-is. `permit` can veto spending the
/// retry/fail-over budget on a failure after which a replay would duplicate
/// a non-idempotent upstream write (see [`retrying_dispatch_gated`]).
///
/// Every attempt is recorded on `telemetry` — the same
/// [`crate::attempt::RoutingTelemetry`] chat, messages and responses use —
/// so the per-attempt usage events and the `aibp_deployment_*` /
/// `aibp_routing_*_fallbacks_total` metrics come out of the one
/// chokepoint (#655). `unsupported` names an `Ok` value that is really the
/// route's own 501 for a provider that lacks the capability: that attempt
/// ends the dispatch like any non-retryable refusal and is recorded as a
/// failed, never-dispatched one rather than as a success.
///
/// A successful attempt also feeds the target's latency to the
/// `least_latency` strategy, exactly as chat does, so a group on that
/// strategy learns its targets on every endpoint of the family. Every
/// attempt is counted in flight for `least_busy` while it runs, and the
/// winner's count is handed back in [`Dispatched::in_flight`].
///
/// The one chokepoint for the single-shot endpoint family — completions,
/// embeddings, rerank, images, audio, videos — so they dispatch Model
/// Groups identically (AIBP-Cloud#1111).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn dispatch_with_failover<T, P, U, F, Fut>(
    state: &crate::ProxyState,
    snapshot: &AibpSnapshot,
    auth: &crate::auth::AuthenticatedKey,
    client: &crate::client_ip::ClientContext,
    requested_name: &str,
    entry: &aibp_core::ResourceEntry<Model>,
    telemetry: &mut crate::attempt::RoutingTelemetry,
    permit: P,
    unsupported: U,
    mut call: F,
) -> Result<Dispatched<T>, ProxyError>
where
    P: Fn(&BridgeError) -> bool,
    U: Fn(&T) -> Option<String>,
    F: FnMut(AttemptModel, TimeoutBudget) -> Fut,
    Fut: std::future::Future<Output = Result<T, ProxyError>>,
{
    use crate::attempt::{AttemptRecord, AttemptTarget};

    let budget_gate = crate::budget::gate(state, snapshot);
    let attempt_models = resolve_attempt_models(
        &state.routing,
        &state.runtime_status,
        &state.pricing,
        snapshot,
        requested_name,
        &entry.id,
        &entry.value,
        RoutingRequest {
            tags: &client.routing_tags,
            headers: Some(&client.headers),
            api_key_id: auth.entry.id.as_str(),
            source_ip: &client.source_ip,
            context_origin: None,
            budget: Some(&budget_gate),
        },
    )?;
    let routing = entry.value.routing.as_ref();
    let retry_on_429 = routing.is_some_and(|r| r.retry_on_429_or_default());
    let fallback_statuses: &[u16] = routing
        .map(|r| r.fallback_on_statuses_or_default())
        .unwrap_or(&[]);
    let n = attempt_models.len();
    let mut last_err: Option<ProxyError> = None;
    for (i, target) in attempt_models.into_iter().enumerate() {
        let pk_id = crate::dispatch::resolve_provider_key(snapshot, &target.model)
            .map(|e| e.id.clone())
            .unwrap_or_default();
        // The routing target's name on the attempt record; empty for a
        // direct model, whose `model_id` already identifies it.
        let target_model = if routing.is_some() {
            target.model.display_name.clone()
        } else {
            String::new()
        };
        let begin = |telemetry: &mut crate::attempt::RoutingTelemetry| {
            telemetry.begin_attempt(AttemptTarget {
                display_name: &target.model.display_name,
                target_model: &target_model,
                model_id: &target.id,
            })
        };
        let member_reservation = match crate::quota::reserve_routing_target(
            state,
            snapshot,
            auth,
            routing.is_some().then_some(crate::quota::RoutingParent {
                name: &entry.value.display_name,
                entry_id: &entry.id,
            }),
            &target.model.display_name,
            &target.id,
            &target.model,
        )
        .await
        {
            Ok(r) => r,
            Err(e) => {
                // A target over its own limits is an attempt that never
                // reached an upstream — recorded, as chat records it, so the
                // failover it forced is visible.
                let (index, kind) = begin(telemetry);
                telemetry.record(
                    state,
                    AttemptRecord {
                        index,
                        kind,
                        target_model: target_model.clone(),
                        target_model_id: target.id.clone(),
                        provider_key_id: pk_id.clone(),
                        status: 429,
                        success: false,
                        error_class: "rate_limit_exceeded".to_string(),
                        error_message: e.to_string(),
                        latency_ms: 0,
                        dispatched: false,
                    },
                );
                last_err = Some(e);
                continue;
            }
        };
        let budget = effective_retries(
            &target.model,
            group_retries_of(&entry.value),
            state.default_retries,
            i + 1 < n,
        );
        let timeouts =
            effective_timeouts(&target.model, Some(&entry.value), state.default_timeouts);
        for attempt_idx in 0..=budget.attempts {
            if attempt_idx > 0 {
                let hint = last_err.as_ref().and_then(|e| match e {
                    ProxyError::Bridge(be) => retry_after_hint(be),
                    _ => None,
                });
                tokio::time::sleep(retry_backoff(attempt_idx as u32, hint)).await;
            }
            let (index, kind) = begin(telemetry);
            let attempt_started = std::time::Instant::now();
            let in_flight = state.runtime_status.count_in_flight(&target.id);
            match call(target.clone(), timeouts).await {
                Ok(value) => {
                    let refusal = unsupported(&value);
                    // The route answered its own 501 without contacting the
                    // provider, so it is no evidence of upstream health.
                    let dispatched = refusal.is_none();
                    let latency_ms = crate::attempt::ms_since(attempt_started);
