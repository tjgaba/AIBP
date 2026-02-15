//! Compose multiple guardrails into one. First [`GuardrailVerdict::Block`]
//! short-circuits the chain; subsequent guardrails are not consulted.
//! The chain attributes each `Block` to the member that fired: it carries
//! the member's configured name in `GuardrailVerdict::Block::guardrail_name`
//! and prefixes the operator-facing `reason` with it (#519 B.4b), so both
//! the wire envelope and the ops logs say WHICH rule blocked.
//! Useful for building a single `Arc<dyn Guardrail>` to hand to the
//! proxy from a config-driven list.

use std::sync::Arc;
use std::time::Instant;

use aibp_core::AppliedGuardrail;
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;

use aibp_core::models::{
    GuardrailEnforcedHit, GuardrailExecution, GuardrailInputMessages, GuardrailMetricsSink,
    GuardrailMonitorHit,
};

use crate::audit::GuardrailAuditLog;
use crate::{
    Guardrail, GuardrailVerdict, Redaction, ScanSegment, SegmentsOutcome, StreamOutputPolicy,
};

/// One chain member: the runtime guardrail plus the operator-facing name
/// and `kind` of the row it was built from. The name is what `Block`
/// verdicts are attributed to; chains built without row context
/// ([`GuardrailChain::new`]) fall back to the impl's static
/// [`Guardrail::name`] for both.
#[derive(Clone)]
struct ChainMember {
    name: String,
    kind: String,
    guardrail: Arc<dyn Guardrail>,
    /// The row's `input_messages`. Lives on the member rather than the
    /// guardrail because it is common to all twelve kinds and none of them
    /// needs to know its own window — the chain narrows what it hands over.
    input_messages: GuardrailInputMessages,
}

impl ChainMember {
    /// Whether this member takes part in the given phase at all. The chain
    /// asks once, here, and skips a member that does not apply — no call
    /// and no execution record — so a single-hook row leaves no trace on
    /// the hook it is not attached to. `runs_on_*` is each kind's own
    /// statement of its hook point, the same one its checks gate on.
    fn applies(&self, input: bool) -> bool {
        if input {
            self.guardrail.runs_on_input()
        } else {
            self.guardrail.runs_on_output()
        }
    }
}

#[derive(Clone)]
pub struct GuardrailChain {
    members: Vec<ChainMember>,
    /// The `{kind, hook}` of each guardrail that materialised into this
    /// chain, captured at build time. Carried onto the telemetry
    /// `UsageEvent` so the dashboard can show which guardrails governed a
    /// request (#379). Empty for chains built via [`GuardrailChain::new`]
    /// (the in-memory test path); populated by the snapshot build points
    /// (`build_chain_from_snapshot` and `GuardrailIndex::resolve`).
    applied: Vec<AppliedGuardrail>,
    /// Per-execution telemetry receiver (AIBP-Cloud#1076). `None` (the
    /// default) records nothing; `LiveGuardrailIndex::resolve` attaches
    /// the metrics layer's sink so every fold below reports each member's
    /// phase/result/duration.
    sink: Option<Arc<dyn GuardrailMetricsSink>>,
    /// Per-REQUEST accumulator of enforcing hits (AIBP-Cloud#1330).
    /// `None` (the default) records nothing; `LiveGuardrailIndex::resolve`
    /// mints a fresh log on every resolve, and a chain is resolved once
    /// per request, so the log never spans two requests. Unlike `sink` —
    /// a process-global metrics receiver — this one is read back by the
    /// handler that emits the request's usage event.
    audit: Option<Arc<GuardrailAuditLog>>,
}

/// The message window each member reads, resolved once per fold.
///
/// `None` when no member narrows — the common case, and the one that must
/// stay allocation-free: `latest_turn_view` clones the request's messages.
fn latest_turn_view_if_needed(members: &[ChainMember], req: &ChatFormat) -> Option<ChatFormat> {
    members
        .iter()
        .any(|m| m.input_messages == GuardrailInputMessages::LatestTurn)
        .then(|| crate::latest_turn_view(req))
}

/// What `m` is allowed to read of `req`.
fn member_input<'a>(
    m: &ChainMember,
    req: &'a ChatFormat,
    narrowed: &'a Option<ChatFormat>,
) -> &'a ChatFormat {
    match m.input_messages {
        GuardrailInputMessages::All => req,
        // `narrowed` is `Some` whenever any member asks for it, so the
        // fallback is unreachable rather than a silent widening.
        GuardrailInputMessages::LatestTurn => narrowed.as_ref().unwrap_or(req),
    }
}

impl std::fmt::Debug for GuardrailChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuardrailChain")
            .field("guardrails", &self.member_names())
            .finish()
    }
}

impl GuardrailChain {
    pub fn new(guardrails: Vec<Arc<dyn Guardrail>>) -> Self {
        Self {
            members: guardrails
                .into_iter()
                .map(|g| ChainMember {
                    name: g.name().to_owned(),
                    kind: g.name().to_owned(),
                    guardrail: g,
                    input_messages: GuardrailInputMessages::All,
                })
                .collect(),
            applied: Vec::new(),
            sink: None,
            audit: None,
        }
    }

    /// Build a chain that also carries each member's configured (row) name
    /// — used for `Block` attribution (#519 B.4b) — and the `{kind, hook}`
    /// of each member for applied-guardrail telemetry (#379). Used by the
    /// snapshot build points; `applied` is expected to line up 1:1 with
    /// `members` (each member's `kind` label is taken from it), but the
    /// chain's runtime behaviour does not depend on that — `applied` is
    /// telemetry-only.
    pub fn new_with_applied(
        members: Vec<(String, Arc<dyn Guardrail>, GuardrailInputMessages)>,
        applied: Vec<AppliedGuardrail>,
    ) -> Self {
        Self {
            members: members
                .into_iter()
                .enumerate()
                .map(|(i, (name, guardrail, input_messages))| ChainMember {
                    kind: applied
                        .get(i)
                        .map(|a| a.kind.clone())
                        .unwrap_or_else(|| guardrail.name().to_owned()),
                    name,
                    guardrail,
                    input_messages,
                })
                .collect(),
            applied,
            sink: None,
            audit: None,
        }
    }

    /// Test shorthand for a chain whose every member is left on
    /// `input_messages: all` — the default, and what the folds behave like
    /// when nothing narrows.
    #[cfg(test)]
    pub fn new_with_applied_all(
        members: Vec<(String, Arc<dyn Guardrail>)>,
        applied: Vec<AppliedGuardrail>,
    ) -> Self {
        Self::new_with_applied(
            members
                .into_iter()
                .map(|(name, g)| (name, g, GuardrailInputMessages::All))
                .collect(),
            applied,
        )
    }

    /// Attach a per-execution telemetry sink (AIBP-Cloud#1076). Called by
    /// `LiveGuardrailIndex::resolve` on every resolved chain; `None`
    /// disables recording (the default for test-built chains).
    pub fn with_metrics_sink(mut self, sink: Option<Arc<dyn GuardrailMetricsSink>>) -> Self {
        self.sink = sink;
        self
    }

    /// Attach the request's enforced-hit and score log
    /// (AIBP-Cloud#1330, #1467). Called by `LiveGuardrailIndex::resolve`
    /// with a freshly minted log; `None` (the default for test-built
    /// chains) records nothing.
    ///
    /// Members that report similarity scores are rebound to the log here.
    /// This is the only point that has both — the index's members are
    /// shared by every request and the log is minted per request — so a
    /// chain that skips it scores nothing, which is why the two are one
    /// call rather than two.
    pub fn with_audit_log(mut self, audit: Option<Arc<GuardrailAuditLog>>) -> Self {
        if let Some(log) = audit.as_ref() {
            for m in &mut self.members {
                if let Some(bound) = m.guardrail.bind_score_log(log) {
                    m.guardrail = bound;
                }
            }
        }
        self.audit = audit;
        self
    }

    /// The similarity scores recorded on this request so far
    /// (AIBP-Cloud#1467). Empty when no scoring guardrail ran or when the
    /// chain carries no log. Non-destructive — see
    /// [`GuardrailAuditLog::score_snapshot`].
    pub fn scores(&self) -> Vec<aibp_core::GuardrailScore> {
        self.audit
            .as_ref()
            .map(|a| a.score_snapshot())
            .unwrap_or_default()
    }

    /// The ENFORCE-mode hits recorded on this request so far: which
    /// configured guardrail masked or blocked, on which hook, with what
    /// per-detector counts. Empty when no guardrail enforced anything (the
    /// dominant case) or when the chain carries no audit log.
    ///
    /// Non-destructive — see [`GuardrailAuditLog::snapshot`].
    pub fn enforced_hits(&self) -> Vec<GuardrailEnforcedHit> {
        self.audit
            .as_ref()
            .map(|a| a.snapshot())
            .unwrap_or_default()
    }

    /// The request's fail-open bypass tag, or `None` when nothing was
    /// bypassed (the dominant case) or the chain carries no audit log.
    /// Non-destructive — see [`GuardrailAuditLog::bypass_reason`].
    pub fn bypass_reason(&self) -> Option<String> {
        self.audit.as_ref().and_then(|a| a.bypass_reason())
    }

    /// Record a bypass the PROXY performed on the chain's behalf, rather
    /// than one a member returned.
    ///
    /// Two caller shapes: a body the scanner cannot read, which the
    /// handler passes through when nothing attached both reads that side
    /// and refuses when it cannot evaluate (#1115); and a held-back stream
    /// that outgrew its cap under `on_buffer_exceeded: fail_open`, released
    /// without an output scan (`output_buffer_exceeded`). No member ran, so
    /// no member can report it, yet the content was screened by nothing —
    /// exactly what the field is read to rule out.
    ///
    /// Reported to BOTH receivers, and they answer different questions.
    /// The audit log keeps the first tag only — it feeds a single
    /// per-request field. The metrics sink counts every call, matching
    /// `aibp_guardrail_bypasses_total`'s per-event meaning on the
    /// execution-driven path, where a chain with three bypassed members
    /// already increments three times.
    ///
    /// No event is counted twice: a bypass recorded here had no execution
    /// to report, and `record_execution` reaches the counter through the
    /// sink's execution method instead. One REQUEST can still produce
    /// both, and legitimately — `audio.rs` records an undecodable
    /// transcript tail here and then scans the decodable remainder, whose
    /// members may themselves fail open. Those are two things that went
    /// unscreened, not one counted twice.
    ///
    /// Counting here rather than only auditing is what keeps
    /// `aibp_guardrail_bypasses_total` symmetric with
    /// `aibp_guardrail_blocks_total`, which already counts the
    /// pre-execution refusals. Without it the SAME unscannable body was
    /// counted when the chain refused and counted nowhere when it let the
    /// request through — the direction an operator is reading the counter
    /// to find.
    ///
    /// The tag is clamped once here so both receivers carry the identical
    /// value; [`GuardrailAuditLog::record_bypass`] clamps too, and the
    /// clamp is idempotent.
    ///
    /// A no-op for whichever receiver the chain does not carry.
    pub fn record_bypass(&self, reason: &str) {
        if self.audit.is_none() && self.sink.is_none() {
            return;
        }
        let tag = crate::bounded_failure_tag(reason);
        if let Some(audit) = self.audit.as_ref() {
            audit.record_bypass(&tag);
        }
        if let Some(sink) = self.sink.as_ref() {
            sink.record_guardrail_bypass(&tag);
        }
    }

    /// Record the proxy's pass-through of a REQUEST body it could not scan
    /// — but only when that pass-through is a bypass.
    ///
    /// The pass-through has two causes and only one of them is one. A chain
    /// where every member that reads the request is fail-open let an
    /// unscreened request through: that is a bypass. A chain where NO member
    /// reads the request never offered to screen it, so nothing was
    /// bypassed and the request left exactly as it would with no guardrail
    /// configured — tagging it would make the field fire on requests that
    /// were never going to be screened, which is the way to make a
    /// negative answer untrustworthy in the other direction.
    ///
    /// Both halves are read off the same member set the refusal gate uses
    /// (#1115), so the two cannot disagree about which chain refuses.
    pub fn record_unevaluable_input_bypass(&self, reason: &str) {
        if Guardrail::runs_on_input(self) && !Guardrail::refuses_unevaluable_input(self) {
            self.record_bypass(reason);
        }
    }

    /// Response-side counterpart of
    /// [`Self::record_unevaluable_input_bypass`].
    pub fn record_unevaluable_output_bypass(&self, reason: &str) {
        if Guardrail::runs_on_output(self) && !Guardrail::refuses_unevaluable_output(self) {
            self.record_bypass(reason);
        }
    }

    /// The request's audit log handle, for a caller that outlives the
    /// chain value: a streaming emitter running inside a `move` closure
    /// after the handler frame is gone, or a handler whose chain is
    /// erased to `Arc<dyn Guardrail>` (the trait carries no `enforced_hits`).
    /// Clone it at the same point `applied()` is snapshotted and read it
    /// with [`GuardrailAuditLog::snapshot`] when the usage event is built.
    ///
    /// `None` for a chain resolved with nothing attached — that request
    /// can never produce an enforced hit, so the absent log and an empty
    /// snapshot mean the same thing.
    pub fn audit_log(&self) -> Option<Arc<GuardrailAuditLog>> {
        self.audit.clone()
    }

    /// The observed input fold. `unmaskable` marks a call site with no
    /// channel to write a mask back: each member is asked through its
    /// `*_unmaskable_observed` hook, and an enforcing mask rule that
    /// matches records `mask_unsupported` instead of passing silently.
    async fn fold_input_observed(
        &self,
        req: &ChatFormat,
        unmaskable: bool,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let mut bypass: Option<String> = None;
        let mut hits: Vec<GuardrailMonitorHit> = Vec::new();
        let narrowed = latest_turn_view_if_needed(&self.members, req);
        for m in self.members.iter().filter(|m| m.applies(true)) {
            let started = Instant::now();
            let input = member_input(m, req, &narrowed);
            let (verdict, member_hits) = if unmaskable {
                m.guardrail.check_input_unmaskable_observed(input).await
            } else {
                m.guardrail.check_input_observed(input).await
            };
            record_execution(
                self.recorders(),
                m,
                "input",
                started,
                &verdict,
                false,
                &member_hits,
                None,
            );
            hits.extend(member_hits);
            if unmaskable && !verdict.is_block() && m.guardrail.redacts_input() {
                let text = input
                    .messages
                    .iter()
                    .map(crate::message_scan_text)
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                self.record_mask_unsupported(m, "input", || m.guardrail.redact_input_text(&text));
            }
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        attribute_block(&m.name, reason, guardrail_name, unavailable),
                        hits,
                    )
                }
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        let verdict = match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        };
        (verdict, hits)
    }

    /// The observed output fold; `unmaskable` as in
    /// [`Self::fold_input_observed`].
    async fn fold_output_observed(
        &self,
        resp: &ChatResponse,
        unmaskable: bool,
    ) -> (GuardrailVerdict, Vec<GuardrailMonitorHit>) {
        let mut bypass: Option<String> = None;
        let mut hits: Vec<GuardrailMonitorHit> = Vec::new();
        for m in self.members.iter().filter(|m| m.applies(false)) {
            let started = Instant::now();
            let (verdict, member_hits) = if unmaskable {
                m.guardrail.check_output_unmaskable_observed(resp).await
            } else {
                m.guardrail.check_output_observed(resp).await
            };
            record_execution(
                self.recorders(),
                m,
                "output",
                started,
                &verdict,
                false,
                &member_hits,
                None,
            );
            hits.extend(member_hits);
            if unmaskable && !verdict.is_block() && m.guardrail.redacts_output() {
                let text = resp.guardrail_output_text();
                self.record_mask_unsupported(m, "output", || m.guardrail.redact_output_text(&text));
            }
            match verdict {
                GuardrailVerdict::Allow => continue,
                GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } => {
                    return (
                        attribute_block(&m.name, reason, guardrail_name, unavailable),
                        hits,
                    )
                }
                GuardrailVerdict::Bypass { reason } => {
                    if bypass.is_none() {
                        bypass = Some(reason);
                    }
                }
            }
        }
        let verdict = match bypass {
            Some(reason) => GuardrailVerdict::Bypass { reason },
            None => GuardrailVerdict::Allow,
        };
        (verdict, hits)
    }

    /// Record what an enforcing mask member matched at a call site that
    /// forwards the content unmodified. Nothing was redacted, so this is
    /// an enforced hit of its own and never a `masked` one, and
    /// `redacted_entity_counts` stays untouched.
    fn record_mask_unsupported(
        &self,
        m: &ChainMember,
        phase: &'static str,
        redact: impl FnOnce() -> Option<Redaction>,
    ) {
        let Some(audit) = self.audit.as_deref() else {
            return;
        };
        let started = Instant::now();
        if let Some(r) = redact() {
            audit.record(
                &m.name,
                phase,
                ACTION_MASK_UNSUPPORTED,
                None,
                started.elapsed(),
                &r.counts,
            );
        }
    }

    /// Borrow both execution receivers for one fold.
    fn recorders(&self) -> Recorders<'_> {
        Recorders {
            sink: self.sink.as_deref(),
            audit: self.audit.as_deref(),
        }
    }

    /// The `{kind, hook}` set of guardrails that governed this request,
    /// in chain order. Empty when the chain was built without applied
    /// metadata (e.g. [`GuardrailChain::new`]).
    pub fn applied(&self) -> &[AppliedGuardrail] {
        &self.applied
    }

    /// The members' configured names, in evaluation order. The snapshot
    /// build points sort rows `created_at`-ascending (id-tiebreak) before
    /// building, so this order is deterministic and matches the dashboard
    /// listing (#519 B.4a).
    pub fn member_names(&self) -> Vec<&str> {
        self.members.iter().map(|m| m.name.as_str()).collect()
    }

    pub fn empty() -> Self {
        Self::new(Vec::new())
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }
}

/// Classify one member execution for the metrics sink (AIBP-Cloud#1076).
///
/// The result is the ENFORCED outcome: a monitor-mode member's downgraded
/// Block surfaces as `would_block` (via its hits), not `blocked`. `masked`
/// only arises on the segment pass — the sync per-field redactors are not
/// timed here. The `error_type` is the bounded per-kind failure tag a
/// `Bypass` carries (e.g. `lakera_timeout`) — and, since AIBP-Cloud#1365,
/// the same tag on a fail-CLOSED block, which is an availability failure
/// wearing a block's clothes.
///
/// `result` deliberately stays `blocked` for that case. It is a shipped
/// Prometheus label (AIBP-Cloud#1076) with operator alerting attached, and
/// splitting its value domain would silently stop an existing
/// `result="blocked"` alert from counting outages. Populating `error_type`
/// only widens an existing label instead, so `sum by (result)` is unchanged
/// while `error_type != "none"` separates the two. The audit event, which
/// is unreleased, does split them — see [`record_execution`].
fn classify_execution<'v>(
    verdict: &'v GuardrailVerdict,
    masked: bool,
    hits: &'v [GuardrailMonitorHit],
) -> (&'static str, Option<&'v str>) {
    match verdict {
        GuardrailVerdict::Block { unavailable, .. } => ("blocked", unavailable.as_deref()),
        GuardrailVerdict::Bypass { reason } => ("bypassed", Some(reason.as_str())),
        GuardrailVerdict::Allow => {
            if masked {
                ("masked", None)
            } else if hits.iter().any(|h| h.action == "would_block") {
                let error_type = hits
                    .iter()
                    .find(|h| h.action == "would_block" && !h.error_type.is_empty())
                    .map(|h| h.error_type.as_str());
                ("would_block", error_type)
            } else if hits.iter().any(|h| h.action == "would_mask") {
                ("would_mask", None)
            } else if hits.iter().any(|h| h.action == "would_mask_unsupported") {
                ("would_mask_unsupported", None)
            } else {
                ("allowed", None)
            }
        }
    }
}

/// `action` of the enforced hit a fail-closed buffer-cap refusal records
/// (#1029): the check never ran, so it is neither `blocked` nor
/// `blocked_unavailable`.
const ACTION_BLOCKED_BUFFER_EXCEEDED: &str = "blocked_buffer_exceeded";

/// `action` of the enforced hit an enforcing mask rule records at a call
/// site that has no channel to write the mask back: the content was
/// forwarded unmodified.
const ACTION_MASK_UNSUPPORTED: &str = "mask_unsupported";

/// The two receivers a fold reports each member execution to: the
/// process-global metrics sink (AIBP-Cloud#1076) and the request's
/// enforced-hit log (AIBP-Cloud#1330). Either may be absent — a
/// test-built chain has neither — and they are gated independently, so a
/// deployment without the metrics layer still produces audit entries.
#[derive(Clone, Copy, Default)]
struct Recorders<'a> {
    sink: Option<&'a dyn GuardrailMetricsSink>,
    audit: Option<&'a GuardrailAuditLog>,
}

/// Report one member execution. `hits` are the MEMBER's own hits from
/// this call, not the fold's accumulator. `counts` are the member's
/// per-entity mask counts, and only the segment pass has any — the check
/// folds pass `None`.
///
/// [`GuardrailAuditLog::record`] takes only the two ENFORCED outcomes the
/// hit array exists to record: `masked` and `blocked`. `allowed` is not an
/// event, and the two `would_*` results belong to
/// `guardrail_monitor_hits` — routing them here would make an enforcing
/// hit indistinguishable from a staged one.
///
/// `bypassed` is recorded too, but onto the log's separate `bypass` slot
/// rather than as a hit: it is what `guardrail_bypassed_reason` is built
/// from, and a bypass enforced nothing, so folding it into an array whose
/// whole meaning is "a policy acted here" would widen that field silently.
///
/// The two are told apart on the audit event (AIBP-Cloud#1365): a member
/// with `fail_open: false` whose upstream is
/// unreachable returns `Block`, not `Bypass`, and records
/// `blocked_unavailable` plus the bounded failure tag rather than
/// `blocked`. That matters because the naive read of `action = "blocked"`
/// is "this content violated policy X" — which, for a provider outage on a
/// fail-closed row, is a wrong answer rather than a missing one, and one a
/// compliance review would act on.
// Five of the eight describe one member execution (verdict, masked, hits,
// counts) plus where to report it; splitting them into a struct would put a
// name on a grouping that exists only here.
#[allow(clippy::too_many_arguments)]
fn record_execution(
    to: Recorders<'_>,
    member: &ChainMember,
    phase: &'static str,
    started: Instant,
    verdict: &GuardrailVerdict,
    masked: bool,
    hits: &[GuardrailMonitorHit],
    counts: Option<&std::collections::BTreeMap<String, u32>>,
) {
    if to.sink.is_none() && to.audit.is_none() {
        return;
    }
    let (result, error_type) = classify_execution(verdict, masked, hits);
    let elapsed = started.elapsed();
    if let Some(sink) = to.sink {
        sink.record_guardrail_execution(&GuardrailExecution {
            guardrail_name: &member.name,
            kind: &member.kind,
            phase,
            result,
            error_type,
            elapsed,
        });
    }
    // A fail-open bypass is not an enforced hit — nothing was masked or
    // refused — but it IS the fact `guardrail_bypassed_reason` exists to
    // report, and every handler already threads this log to its usage
    // event. Recording it here is what makes the field reach the non-chat
    // routes: they read the log, not a hand-threaded out-param.
    if let (Some(audit), Some(tag)) = (to.audit, verdict.bypass_reason()) {
        audit.record_bypass(tag);
    }
    if let (Some(audit), "blocked" | "masked") = (to.audit, result) {
        // A `blocked` member reports no counts: the block short-circuits
        // before any span is rewritten, and the reason stays off the event
        // (#153 no-leak). Counts ride an APPLIED mask only — the same
        // invariant `redacted_entity_counts` upholds in `fold_segments`,
        // so the two attributions on one event cannot disagree.
        let empty = std::collections::BTreeMap::new();
        let counts = match (result, counts) {
            ("masked", Some(counts)) => counts,
            _ => &empty,
        };
        // A tagged block is an outage, not a policy decision. Splitting it
        // into its own action — rather than leaving it to a reader who
        // remembers to also check `error_type` — is what makes the naive
        // query `action = 'blocked'` correct by construction
        // (AIBP-Cloud#1365).
        let action = match (result, error_type) {
            ("blocked", Some(_)) => "blocked_unavailable",
            _ => result,
        };
        audit.record(&member.name, phase, action, error_type, elapsed, counts);
    }
}

/// Attribute a member's `Block` verdict to its configured name: fill
/// `guardrail_name` and prefix the ops-log `reason`. A verdict that is
/// already attributed (a nested chain) passes through untouched so the
/// innermost — most specific — name wins and the reason isn't
/// double-prefixed.
fn attribute_block(
    member_name: &str,
    reason: String,
    guardrail_name: Option<String>,
    // Carried through untouched: whether the block was a content decision
    // or a fail-closed availability failure is the member's fact, not the
    // chain's, and re-attributing the name must not lose it
    // (AIBP-Cloud#1365).
    unavailable: Option<String>,
) -> GuardrailVerdict {
    match guardrail_name {
        Some(_) => GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        },
        None => GuardrailVerdict::Block {
            reason: format!("guardrail '{member_name}': {reason}"),
            guardrail_name: Some(member_name.to_owned()),
            unavailable,
        },
    }
}

#[async_trait]
impl Guardrail for GuardrailChain {
    fn name(&self) -> &'static str {
        "chain"
    }

    fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// The strictest streamed-output policy across the chain's
    /// **output-hook** members. Only guardrails that actually inspect the
    /// output influence hold-back; an input-only member must not force the
    /// response to buffer (#466). If any output member wants hold-back, the
    /// whole stream holds back and the full chain's `check_output` runs on
    /// the held content.
    fn stream_output_policy(&self) -> StreamOutputPolicy {
        self.members
            .iter()
            .filter(|m| m.guardrail.runs_on_output())
            .map(|m| m.guardrail.stream_output_policy())
            .fold(
                StreamOutputPolicy::EndOfStreamCheck,
                StreamOutputPolicy::stricter,
            )
    }

    fn runs_on_output(&self) -> bool {
        self.members.iter().any(|m| m.guardrail.runs_on_output())
    }

    fn record_output_bypass(&self, reason: &str) {
        self.record_bypass(reason);
    }

    /// The member whose cap is the one [`Self::stream_output_policy`]
    /// folded to: the smallest `max_buffer_bytes` among output members of
    /// the chain policy's own rank (a `window` member does not set a chain
    /// that has a `buffer_full` member), the first in chain order on a tie —
    /// the row an operator raises, not the chain.
    fn output_buffer_owner(&self) -> Option<&str> {
        let chain_policy = std::mem::discriminant(&self.stream_output_policy());
        let mut owner: Option<(&str, usize)> = None;
        for m in self.members.iter().filter(|m| m.guardrail.runs_on_output()) {
            let policy = m.guardrail.stream_output_policy();
            if std::mem::discriminant(&policy) != chain_policy {
                continue;
            }
            if let Some((max_buffer_bytes, _)) = policy.hold_cap() {
                if owner.is_none_or(|(_, cap)| max_buffer_bytes < cap) {
                    owner = Some((&m.name, max_buffer_bytes));
                }
            }
        }
        owner.map(|(name, _)| name)
    }

    /// Audits the refusal against [`Self::output_buffer_owner`].
    fn record_output_buffer_exceeded(&self) {
        let Some(audit) = self.audit.as_deref() else {
            return;
        };
        if let Some(name) = self.output_buffer_owner() {
            audit.record(
                name,
                "output",
                ACTION_BLOCKED_BUFFER_EXCEEDED,
                None,
                std::time::Duration::ZERO,
                &std::collections::BTreeMap::new(),
            );
        }
    }

    /// `true` when at least one member inspects the request. An empty
    /// chain — and a chain whose every member is attached on the output
    /// hook alone — reports `false`, so a caller can tell "guardrails are
    /// attached" apart from "a guardrail will read this request".
    fn runs_on_input(&self) -> bool {
        self.members.iter().any(|m| m.guardrail.runs_on_input())
    }

    fn fails_closed_on_input(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.fails_closed_on_input())
    }

    fn fails_closed_on_output(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.fails_closed_on_output())
    }

    /// The strictest member decides — but both halves must hold on the
    /// SAME member. A chain of [output-only fail-closed, input-only
    /// fail-open] reads the request and contains a fail-closed row, yet
    /// no single member both reads the request AND refuses when it
    /// cannot, so nothing there justifies refusing one. Folding the two
    /// predicates separately would get that case wrong.
    fn refuses_unevaluable_input(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.refuses_unevaluable_input())
    }

    fn refuses_unevaluable_output(&self) -> bool {
        self.members
            .iter()
            .any(|m| m.guardrail.refuses_unevaluable_output())
    }

    /// A nested chain binds its own members and answers `Some` only when
    /// one of them took the bind — so an outer chain replaces this member
    /// exactly when doing so changes anything.
    fn bind_score_log(&self, log: &Arc<GuardrailAuditLog>) -> Option<Arc<dyn Guardrail>> {
        let mut bound = self.clone();
        let mut any = false;
        for m in &mut bound.members {
            if let Some(g) = m.guardrail.bind_score_log(log) {
                m.guardrail = g;
                any = true;
            }
        }
        any.then(|| Arc::new(bound) as Arc<dyn Guardrail>)
    }

    async fn check_input(&self, req: &ChatFormat) -> GuardrailVerdict {
        let mut bypass: Option<String> = None;
        let narrowed = latest_turn_view_if_needed(&self.members, req);
        for m in self.members.iter().filter(|m| m.applies(true)) {
            let started = Instant::now();
            let verdict = m
                .guardrail
                .check_input(member_input(m, req, &narrowed))
                .await;
            record_execution(
                self.recorders(),
                m,
