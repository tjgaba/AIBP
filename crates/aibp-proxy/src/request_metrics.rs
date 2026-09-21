//! The one chokepoint for the per-request outcome metrics every handler
//! emits once dispatch has produced a response.
//!
//! # When a request is recorded, and what `elapsed` measures
//!
//! A request is recorded once, at its end, with the status it ended on and
//! the time from arrival to that end. For a non-streamed response that is
//! the handler's return. For a STREAMED response it is the end of the
//! stream: the handler parks a [`PendingRequestMetrics`] beside its
//! access-log line, and it is recorded with the request's terminal usage
//! event — `200` for a stream delivered to its end, `499` for one the caller
//! abandoned (including a body dropped before it was ever read), the
//! failure's status (`502`, `504`, an in-stream `4xx`) for one an upstream
//! error ended. So for streams the duration families measure the whole
//! stream, not time to response start, and a stream that fails after its
//! head counts as a failure.
//!
//! One open-ended body is still recorded at its head: the
//! `/v1/videos/:id/content` relay files no usage event (the submission
//! was metered), so there is no terminal emit to park on.
//!
//! A caller that leaves before the response head is written is NOT
//! recorded here — it never had a response. It is counted by
//! `aibp_proxy_client_cancelled_requests_total` alone.
//!
//! Time to first token is `aibp_request_ttft_seconds`; the SLO view of the same
//! whole-request duration is `aibp_request_e2e_latency_seconds`, whose
//! `downstream` side is recorded by the same emit as the request families
//! (every route but `/v1/realtime`), so a route that counts its requests
//! cannot leave it out.
//!
//! Three families ride on a single call:
//!
//! - `aibp_requests_total` / `aibp_request_duration_seconds` — the legacy
//!   compatibility series, four labels, every endpoint.
//! - `aibp_proxy_requests_total` / `aibp_proxy_failed_requests_total` /
//!   `aibp_proxy_request_duration_seconds` — the detailed series over ALL
//!   proxied traffic.
//! - `aibp_llm_requests_total` / `aibp_llm_request_duration_seconds` — the
//!   subset of the above that is a model-inference call, per
//!   [`LLM_ENDPOINTS`].
//!
//! Splitting the two tiers is the point: an MCP tool call, a batch-file
//! upload and a 413 are all proxy requests, but counting them as LLM
//! requests would corrupt every per-request token/cost average and the LLM
//! success rate. What is NOT a judgement call is that both tiers must cover
//! every endpoint — before AIBP-Cloud#1234 only chat + messages emitted the
//! detailed families at all, so ten endpoints were absent from the
//! success-rate and request-count queries built on them while still showing
//! up in the legacy series.
//!
//! [`record_usage`] is the companion emit for what the request consumed —
//! the token families, which had the same coverage problem, in
//! three different shapes (see its own docs).
//!
//! Handlers call [`record`] and [`record_usage`] instead of touching
//! `Metrics` directly, and the tier is decided from the endpoint rather than
//! by the caller, so a new endpoint cannot land with a half-wired label set —
//! the same anti-drift move `usage_attr` makes for the UsageEvent side.
//!
//! Two endpoints are model inference but report no tokens by nature —
//! `/v1/audio/speech` (billed per input character) and `/v1/videos` (per
//! video). They count as requests and contribute nothing to the token
//! families, so aggregate tokens-per-request is only meaningful per
//! `endpoint`, never summed across all of them.

use std::borrow::Cow;
use std::time::Duration;

use aibp_core::{AibpSnapshot, ApiKey};
use aibp_obs::{LatencySide, LlmUsage, RequestLabels, RequestOutcome, UsageLabels};

use crate::auth::AuthenticatedKey;
use crate::state::ProxyState;
use crate::usage_attr::PkLabels;

/// Label value every `RequestLabels` field falls back to when the path
/// never resolved it. Matches `RequestLabels::default()`.
pub(crate) const UNKNOWN: &str = "unknown";

/// Caller identity for the detailed label set.
#[derive(Clone, Copy)]
pub(crate) struct Caller<'a> {
    pub api_key_id: &'a str,
    pub api_key_name: &'a str,
    pub team_id: &'a str,
    pub team_name: &'a str,
    pub user_id: &'a str,
    pub user_name: &'a str,
}

impl<'a> Caller<'a> {
    pub(crate) fn new(auth: &'a AuthenticatedKey) -> Self {
        let key = auth.key();
        Self {
            api_key_id: &auth.entry.id,
            api_key_name: auth.api_key_name().unwrap_or(UNKNOWN),
            team_id: key.team_id.as_deref().unwrap_or(UNKNOWN),
            team_name: auth.team_name().unwrap_or(UNKNOWN),
            user_id: key.user_id.as_deref().unwrap_or(UNKNOWN),
            user_name: auth.user_name().unwrap_or(UNKNOWN),
        }
    }

    /// Recover an owned caller from the request's dispatch snapshot.
    /// Capture this before starting a stream so key deletion or reassignment
    /// cannot change the caller attributed to the completed request.
    pub(crate) fn from_api_key_id(snap: &aibp_core::AibpSnapshot, api_key_id: &str) -> Owned {
        let entry = snap.apikeys.get_by_id(api_key_id);
        let key = entry.as_ref().map(|e| &e.value);
        let owner = key.map(|k| aibp_core::KeyOwnerNames::resolve(snap, k));
        let owned = |v: Option<&str>| v.map(str::to_owned);
        Owned {
            api_key_id: api_key_id.to_owned(),
            api_key_name: owned(key.and_then(ApiKey::telemetry_name)),
            team_id: key.and_then(|k| k.team_id.clone()),
            team_name: owned(owner.as_ref().and_then(|o| o.team_name())),
            user_id: key.and_then(|k| k.user_id.clone()),
            user_name: owned(key.zip(owner.as_ref()).and_then(|(k, o)| o.user_name(k))),
        }
    }

    /// A path that gave up before it could attribute the request to a team
    /// or user — the pre-dispatch rejections. `api_key_id` is `Some` once
    /// the auth extractor has run and `None` for the middleware
    /// short-circuits that precede it (see `reject`).
    pub(crate) fn unattributed(api_key_id: Option<&'a str>) -> Self {
        Self {
            api_key_id: api_key_id.unwrap_or(UNKNOWN),
            api_key_name: UNKNOWN,
            team_id: UNKNOWN,
            team_name: UNKNOWN,
            user_id: UNKNOWN,
            user_name: UNKNOWN,
        }
    }
}

/// Owning form of [`Caller`], for the snapshot lookup whose strings cannot
/// outlive the guard. Call [`Owned::as_caller`] at the emit.
#[derive(Clone)]
pub(crate) struct Owned {
    api_key_id: String,
    api_key_name: Option<String>,
    team_id: Option<String>,
    team_name: Option<String>,
    user_id: Option<String>,
    user_name: Option<String>,
}

impl Owned {
    /// The owning form of [`Caller::new`].
    pub(crate) fn from_auth(auth: &AuthenticatedKey) -> Self {
        Self::from_caller(Caller::new(auth))
    }

    pub(crate) fn from_caller(c: Caller<'_>) -> Self {
        let known = |v: &str| (v != UNKNOWN).then(|| v.to_owned());
        Self {
            api_key_id: c.api_key_id.to_owned(),
            api_key_name: known(c.api_key_name),
            team_id: known(c.team_id),
            team_name: known(c.team_name),
            user_id: known(c.user_id),
            user_name: known(c.user_name),
        }
    }

    pub(crate) fn as_caller(&self) -> Caller<'_> {
        Caller {
            api_key_id: &self.api_key_id,
            api_key_name: self.api_key_name.as_deref().unwrap_or(UNKNOWN),
            team_id: self.team_id.as_deref().unwrap_or(UNKNOWN),
            team_name: self.team_name.as_deref().unwrap_or(UNKNOWN),
            user_id: self.user_id.as_deref().unwrap_or(UNKNOWN),
            user_name: self.user_name.as_deref().unwrap_or(UNKNOWN),
        }
    }
}

/// What the handler resolved about the upstream it reached, or tried to.
/// [`Upstream::default()`] is the shape of a request that failed before
/// resolution; a handler fills in only the fields its endpoint has.
#[derive(Clone, Copy)]
pub(crate) struct Upstream<'a> {
    pub provider: &'a str,
    /// MUST be bounded: a name that already resolved against the snapshot,
    /// or `usage_attr::metric_model_label()` output on any path that can
    /// fire before resolution. The raw client-supplied `model` is
    /// attacker-controlled cardinality (#451).
    pub model: &'a str,
    pub upstream_model: &'a str,
    /// The attempt's ProviderKey id AND its readable name, resolved
    /// together by `usage_attr::ResolvedPk` (#941). Taking the pair rather
    /// than a bare id is deliberate: the name used to be looked up inside
    /// each emit, so a request paid one snapshot read per emit and a new
    /// call site could not tell it was doing so.
    pub pk: PkLabels<'a>,
    pub stream: bool,
    pub is_fallback: bool,
}

impl Default for Upstream<'_> {
    fn default() -> Self {
        Self {
            provider: UNKNOWN,
            model: UNKNOWN,
            upstream_model: UNKNOWN,
            pk: PkLabels::default(),
            stream: false,
            is_fallback: false,
        }
    }
}

/// Whether the caller addressed an ensemble model. See [`LastTarget::new`].
fn is_ensemble(snap: &AibpSnapshot, requested_model: &str) -> bool {
    !requested_model.is_empty()
        && crate::model_resolve::resolve_model(snap, requested_model)
            .is_some_and(|entry| entry.value.is_ensemble())
}

/// The upstream a request had committed to when it FAILED, recovered from
/// the request's attribution cell.
///
/// A handler's failure branch holds a `ProxyError`, which carries no
/// upstream identity, so every failed request used to emit
/// [`Upstream::default()`] — `provider="unknown"`, no ProviderKey — even
/// when it had reached a real provider and been answered 5xx. That split
/// one ProviderKey's successes and failures across two label sets, so a
/// failure rate grouped by `provider` reported 0% for every real provider
/// and 100% for `unknown` (AIBP-Cloud#1325).
///
/// Names the LAST target the request selected. Under retry / fallback that
/// is the attempt whose error the caller was actually served, which is the
/// same attempt the access log's routing telemetry ends on.
///
/// Still `unknown` for a request that failed BEFORE selecting a target —
/// model-not-found, an input guardrail block, a budget refusal. Those
/// never reached a provider, so there is nothing to attribute and the
/// placeholder is the honest answer.
