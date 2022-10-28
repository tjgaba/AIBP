//! Per-request collection of ENFORCE-mode guardrail hits
//! (AIBP-Cloud#1330 audit chain).
//!
//! Enforcing outcomes were, until this module, visible only as Prometheus
//! aggregates (`GuardrailMetricsSink`, AIBP-Cloud#1076) and — for blocks —
//! as an operator-facing error string. Neither answers the per-request
//! audit question: *which configured policy rewrote or refused THIS
//! request*. Monitor mode already answered it via
//! `UsageEvent::guardrail_monitor_hits`; enforcing mode did not.
//!
//! [`LiveGuardrailIndex::resolve`](crate::LiveGuardrailIndex::resolve)
//! mints one log per resolved chain — and a chain is resolved once per
//! request — so the log's lifetime is the request's. The handler reads it
//! back with [`GuardrailChain::enforced_hits`](crate::GuardrailChain::enforced_hits)
//! when it builds the telemetry event.
//!
//! The same log carries the similarity summaries a `kind: semantic`
//! guardrail produces (AIBP-Cloud#1467). They ride here rather than in a
//! second per-request object because the handle is already threaded to
//! every point that builds a usage event, and a score is recorded on the
//! same executions this log already sees — including the ones that allowed.
//!
//! It also carries the request's fail-open bypass tag, which
//! `usage_events.guardrail_bypassed_reason` is built from. It rides here
//! rather than through a per-handler out-param for the same reason the
//! scores do: this handle is already threaded to every point that builds a
//! usage event, and a bypass is recorded on an execution this log already
//! sees.
//!
//! And it carries the resolved chain's `{kind, hook}` set, which
//! `usage_events.applied_guardrails` is built from. That set is fixed at
//! resolve time, but it rides here for the same reason: a failure event
//! is built in the handler's outer frame, which holds this handle and
//! nothing else from the chain.
//!
//! Names, counts, indices and bounded failure tags only: the matched value,
//! the block reason, the screened text and the example text never enter
//! this log (#153 / #932 no-leak criterion).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

use aibp_core::models::{AppliedGuardrail, GuardrailEnforcedHit, GuardrailScore};

/// Coalescing key: one entry per guardrail row, per hook, per action —
/// and, for the one action that carries a cause, per cause. The cause is
/// part of the key rather than merged in because two different causes are
/// two different facts; in practice a member refuses at most once per
/// hook, so the extra dimension adds no entries.
type HitKey = (String, &'static str, &'static str, String);

/// Coalescing key for similarity scores: one entry per guardrail row, per
/// hook, per example list. Deliberately NOT keyed by screened text — the
/// point of the score entry is the closest call across a request, not a
/// row per message (see [`GuardrailScore`]).
type ScoreKey = (String, &'static str, &'static str);

/// Per-request accumulator of enforced guardrail hits and similarity
/// scores.
///
/// Coalescing matters for correctness, not just tidiness: the redacting
/// hooks run once per JSON string leaf on the `/mcp` path, so a tool
/// result with forty scannable leaves would otherwise produce forty
/// identical entries. Entries merge by
/// `(guardrail_name, hook, action, error_type)`, summing per-detector
/// counts and elapsed time.
#[derive(Debug, Default)]
pub struct GuardrailAuditLog {
    hits: Mutex<BTreeMap<HitKey, GuardrailEnforcedHit>>,
    /// Similarity screening summaries (AIBP-Cloud#1467), merged by
    /// `(guardrail_name, hook, direction)`. A separate map rather than a
    /// second action on `hits`: a score is recorded on every execution,
    /// including the ones that allowed, so folding it into the enforced-hit
    /// array would silently widen a field whose whole meaning is "a policy
    /// acted here".
    scores: Mutex<BTreeMap<ScoreKey, GuardrailScore>>,
    /// The request's first fail-open bypass tag, for
    /// `usage_events.guardrail_bypassed_reason`. Not a map: a bypass is
    /// one fact per request, and the field it feeds is a single string.
    bypass: Mutex<Option<String>>,
    /// The `{kind, hook}` of every member of the chain this log was minted
    /// for.
    applied: Vec<AppliedGuardrail>,
}

impl GuardrailAuditLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// A log for a chain whose members are `applied`.
    pub fn for_applied(applied: Vec<AppliedGuardrail>) -> Self {
        Self {
            applied,
            ..Self::default()
        }
    }

    /// The `{kind, hook}` set of the chain this log was minted for.
    pub fn applied(&self) -> &[AppliedGuardrail] {
        &self.applied
    }

    /// Record one enforcing outcome. `counts` is empty for both refusal
    /// actions. `error_type` is the bounded cause carried by
    /// `blocked_unavailable` and `None` everywhere else
    /// (AIBP-Cloud#1365).
    ///
    /// A poisoned lock is swallowed rather than propagated: losing an
    /// audit entry is bad, but panicking a request that a guardrail just
    /// allowed through is worse.
    pub fn record(
        &self,
        guardrail_name: &str,
        hook: &'static str,
        action: &'static str,
        error_type: Option<&str>,
        elapsed: Duration,
        counts: &BTreeMap<String, u32>,
    ) {
        let Ok(mut hits) = self.hits.lock() else {
            return;
        };
        let error_type = error_type.unwrap_or_default();
        let entry = hits
            .entry((
                guardrail_name.to_owned(),
                hook,
                action,
                error_type.to_owned(),
            ))
            .or_insert_with(|| GuardrailEnforcedHit {
                guardrail_name: guardrail_name.to_owned(),
                hook: hook.to_owned(),
