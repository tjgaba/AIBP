//! Application helpers for PII redaction (#932 / AIBP-Cloud#932).
//!
//! `aibp-guardrails` owns detection and the text→text rewrite
//! ([`Guardrail::redact_input_text`] / [`Guardrail::redact_output_text`]);
//! this module owns WHERE the rewrite is applied on each wire shape:
//!
//! - request side: the normalised [`ChatFormat`] (chat/completions), the
//!   Anthropic-native `/v1/messages` body, the `/v1/responses` body, the
//!   legacy completions `prompt`, and embeddings `input` — message text
//!   only, mirroring the scan surface of `check_input`;
//! - response side: [`ChatResponse`] content + tool-call arguments, the
//!   Anthropic-native response JSON, and buffered streamed chunks
//!   (channel-reassembly: a masked span can cross chunk boundaries, so
//!   each content channel is concatenated, rewritten once, and the full
//!   rewritten text re-emitted on the channel's first chunk).
//!
//! Every helper returns per-detector match counts (detector names only,
//! never values) which callers merge into `usage_events
//! .redacted_entity_counts`.
//!
//! The walkers are also the scan surface of the local guardrail kinds
//! (`keyword`, `pii` — #1027): [`moderate_body`] collects what a walker
//! offers and those kinds judge each slot on its own. A slot a walker does
//! not offer is a slot they never judge, so a new scanned field is offered
//! here — rewritable, or through `Guardrail::observe_unrewritable` when it
//! cannot be rewritten.

use std::collections::BTreeMap;
use std::ops::Range;

use aibp_gateway::{ChatChunk, ChatFormat, ChatResponse, Role};
use aibp_guardrails::Guardrail;
use serde_json::Value;

/// detector name → masked-span count. Mirrors
/// `UsageEvent::redacted_entity_counts`.
pub type RedactionCounts = BTreeMap<String, u32>;

/// Merge `from` into `into` (repeated small helper; counts are tiny maps).
pub fn merge_counts(into: &mut RedactionCounts, from: RedactionCounts) {
    for (k, v) in from {
        *into.entry(k).or_insert(0) += v;
    }
}

/// Which side's redactor to run, and — on the request side — which part of
/// the conversation the text belongs to. The two sides can be configured
/// independently (`hook_point`), so every JSON-walking helper takes this
/// rather than hardcoding one.
///
/// The request side splits because a guardrail row may carry
/// `input_messages: latest_turn`, which narrows it to the part of the
/// conversation the model has not answered yet. Carrying the split in this
/// type rather than in a parallel argument is what makes it total: every
/// slot a walker offers has to name which half it is in, and the compiler
/// asks the question at each new one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Request text inside the latest-turn window: this turn's user
    /// message and the tool results answering it. Every input guardrail
    /// reads it. Also the direction a caller names for a whole-request
    /// pass, and the only one the single-input surfaces ever use.
    Input,
    /// Request text the model has already replied to, plus every system
    /// message. Only rows left on `input_messages: all` read it.
    InputHistory,
    Output,
    /// Response text restating a slot the walk already offered — a
    /// Responses stream's aggregate events repeat its deltas. Rewritten
    /// like [`Direction::Output`]; a collector records it as
    /// [`aibp_guardrails::SegmentRole::Echo`] so it is counted once.
    OutputEcho,
}

impl Direction {
    /// Request side, either window.
    pub fn is_input(self) -> bool {
        matches!(self, Direction::Input | Direction::InputHistory)
    }

    /// The request-side direction for a slot, given whether it sits inside
    /// the latest-turn window.
    fn input_window(in_latest_turn: bool) -> Self {
        if in_latest_turn {
            Direction::Input
        } else {
            Direction::InputHistory
        }
    }
}

fn redact_str(
    chain: &dyn Guardrail,
    dir: Direction,
    text: &str,
) -> Option<aibp_guardrails::Redaction> {
    match dir {
        Direction::Input => chain.redact_input_text_in_turn(text, true),
        Direction::InputHistory => chain.redact_input_text_in_turn(text, false),
        Direction::Output => chain.redact_output_text(text),
        Direction::OutputEcho => chain.redact_output_echo(text),
    }
}

// ─── Remote segment moderation (kind=bedrock mask write-back) ────────────────
//
// A Bedrock guardrail whose PII action is ANONYMIZE returns the masked
// replacement text from the SAME `ApplyGuardrail` call that yields the
// verdict — an async, whole-request rewrite that can't implement the sync
// per-field redact contract above. The bridge works in three walker
// passes over one wire body, all using the SAME wire-shape walker so slot
// enumeration order is identical by construction:
//
//   1. collect: a probe guardrail records every text slot the walker
//      offers (rewriting nothing);
//   2. one remote call: the chain's segment fold sends the slots as one
//      content block each and returns verdict + positionally-aligned
//      masked texts;
//   3. apply: a second probe guardrail replaces slot i with masked[i].
//
// Call sites pair this with `check_*_non_segment` so a segment-moderating
// member is consulted exactly once per hook. Families without a wire
// walker (embeddings, rerank, images, audio, passthrough, MCP) keep the
// plain `check_*` path, where an ANONYMIZE disposition still maps to
// Block — there is no write-back channel, and releasing the un-masked
// content would defeat the operator's policy.

/// Marker count key [`SegmentApplier`] attaches to each rewritten slot.
/// Several walkers discard a rewrite whose counts are empty (their
/// "did anything change" gate); the marker makes those gates fire. It is
/// never surfaced: [`moderate_body`] discards the apply-walk's returned
/// counts and reports the provider's entity counts instead.
const SEGMENT_APPLY_MARKER: &str = "__segment_apply__";

/// Pass-1 probe: records every text slot the walker offers, with the
/// latest-turn window each one belongs to, plus the slots the walker
/// judges without rewriting (object keys, tool names). Never rewrites, so
/// the body is bit-identical after the collect walk.
#[derive(Default)]
struct SegmentCollector {
    segments: std::sync::Mutex<Vec<aibp_guardrails::ScanSegment>>,
}

impl SegmentCollector {
    /// Everything collected, in walk order.
    fn take(&self) -> Vec<aibp_guardrails::ScanSegment> {
        std::mem::take(&mut *self.segments.lock().expect("collector poisoned"))
    }

    fn push(&self, text: &str, role: aibp_guardrails::SegmentRole, in_latest_turn: bool) {
        self.segments
            .lock()
            .expect("collector poisoned")
            .push(aibp_guardrails::ScanSegment {
                text: text.to_owned(),
                role,
                in_latest_turn,
            });
    }

    fn record(&self, text: &str, in_latest_turn: bool) -> Option<aibp_guardrails::Redaction> {
        self.push(
            text,
            aibp_guardrails::SegmentRole::Rewritable,
            in_latest_turn,
        );
        None
    }
}

impl Guardrail for SegmentCollector {
    fn name(&self) -> &'static str {
        "segment-collector"
    }
    fn redacts_input(&self) -> bool {
        true
    }
    fn redacts_output(&self) -> bool {
        true
    }
    fn redact_input_text(&self, text: &str) -> Option<aibp_guardrails::Redaction> {
        self.record(text, true)
    }
    // The window arrives here and nowhere else: `redact_str` routes every
    // request-side slot through this method, so overriding the plain one
    // alone would collect the text and lose which half it came from.
    fn redact_input_text_in_turn(
        &self,
        text: &str,
        in_latest_turn: bool,
    ) -> Option<aibp_guardrails::Redaction> {
        self.record(text, in_latest_turn)
    }
    fn redact_output_text(&self, text: &str) -> Option<aibp_guardrails::Redaction> {
        self.record(text, true)
    }
    fn observe_unrewritable(
        &self,
        text: &str,
        role: aibp_guardrails::SegmentRole,
        in_latest_turn: bool,
    ) {
        self.push(text, role, in_latest_turn);
    }
    fn redact_output_echo(&self, text: &str) -> Option<aibp_guardrails::Redaction> {
        self.push(text, aibp_guardrails::SegmentRole::Echo, true);
        None
    }
}

/// The segments `walk` offers, collected without rewriting anything — for
/// a call site with no held body to hand [`moderate_body`], which builds
/// the slots itself and runs the local pass on them directly.
pub fn collect_segments(walk: impl FnOnce(&dyn Guardrail)) -> Vec<aibp_guardrails::ScanSegment> {
    let collector = SegmentCollector::default();
    walk(&collector);
    collector.take()
}

/// Offer a slot the walker judges but never rewrites. Empty text is
/// skipped, like an empty rewritable slot.
fn offer_unrewritable(
    chain: &dyn Guardrail,
    dir: Direction,
    text: &str,
    role: aibp_guardrails::SegmentRole,
) {
    if !text.is_empty() {
        chain.observe_unrewritable(text, role, dir != Direction::InputHistory);
    }
}

/// A tool name is structural — masking it would break the call it
/// identifies — so it is judged and forwarded: a block rule refuses, a
/// mask hit passes.
fn offer_tool_name(chain: &dyn Guardrail, dir: Direction, name: Option<&Value>) {
    if let Some(name) = name.and_then(Value::as_str) {
        offer_unrewritable(chain, dir, name, aibp_guardrails::SegmentRole::ScanOnly);
    }
}

/// Pass-3 probe: replaces the i-th offered slot with `masked[i]`.
/// Positional by construction — the walker offers slots in the same
/// order the collector recorded them (same walker, same body state).
struct SegmentApplier {
    state: std::sync::Mutex<ApplierState>,
}

struct ApplierState {
    masked: Vec<String>,
    cursor: usize,
}

impl SegmentApplier {
    fn new(masked: Vec<String>) -> Self {
        Self {
            state: std::sync::Mutex::new(ApplierState { masked, cursor: 0 }),
        }
    }

    fn apply(&self, original: &str) -> Option<aibp_guardrails::Redaction> {
        let mut st = self.state.lock().expect("applier poisoned");
        let i = st.cursor;
        st.cursor += 1;
        match st.masked.get(i) {
            Some(m) if m != original => Some(aibp_guardrails::Redaction {
                text: m.clone(),
                counts: std::iter::once((SEGMENT_APPLY_MARKER.to_owned(), 1)).collect(),
            }),
            _ => None,
        }
    }

    /// Warn when the apply walk offered a different slot count than the
    /// mask carries — the extra/missing slots kept their originals (the
    /// per-slot `get` above never misassigns), this is diagnostics only.
    fn warn_if_misaligned(&self) {
        let st = self.state.lock().expect("applier poisoned");
        if st.cursor != st.masked.len() {
            tracing::warn!(
                offered = st.cursor,
                masked = st.masked.len(),
                "segment apply walk drifted from collect walk; \
                 unmatched slots kept their original text",
            );
        }
    }
}

impl Guardrail for SegmentApplier {
    fn name(&self) -> &'static str {
        "segment-applier"
    }
    fn redacts_input(&self) -> bool {
        true
    }
    fn redacts_output(&self) -> bool {
        true
    }
    fn redact_input_text(&self, text: &str) -> Option<aibp_guardrails::Redaction> {
        self.apply(text)
    }
    fn redact_output_text(&self, text: &str) -> Option<aibp_guardrails::Redaction> {
        self.apply(text)
    }
}

/// Complete one hook's moderation over a wire body: fold the already-run
/// `check_*_non_segment` verdict with the two segment passes, both fed by
/// ONE collect walk of `walk`:
///
/// - the local pass (`keyword`, `pii`, #1027) judges each collected slot on
///   its own — the same slots the sync mask pass rewrites, so a block, a
///   monitor `would_mask` and an enforced mask cannot disagree;
/// - the remote segment pass (Bedrock, Presidio, Lakera, Aliyun AI,
///   custom) moderates the rewritable slots in one provider call and its
///   masked replacements are written back through `walk`; the provider's
///   entity counts merge into `counts_out` (names only — #932 no-leak).
///
/// Nothing runs when the check already blocked (the request is dead —
/// don't burn a provider call), and each pass is skipped when the chain
/// has no member for it.
///
/// `model` is the model the request addressed, exactly as the check pass
/// saw it in `ChatFormat::model`, so a segment member that exposes it (a
/// `custom` script's `ctx.model`) reads the same value on either pass.
/// Input only: the output hook passes `None`.
pub async fn moderate_body(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aibp_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aibp_core::models::GuardrailMonitorHit>,
    walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aibp_guardrails::GuardrailVerdict {
    moderate_body_inner(
        chain,
        dir,
        model,
        non_segment_verdict,
        counts_out,
        monitor_hits_out,
        Vec::new(),
        LocalSegments::Walk(Vec::new()),
        walk,
    )
    .await
}

/// [`moderate_body`] plus text that must be SCANNED but must never be
/// written back.
///
/// The walker is both the collect pass and the apply pass, so a slot it
/// offers is a slot the provider may rewrite. That makes it the wrong place
/// for a signed Anthropic `thinking` block: the block has to reach the
/// screening call (an operator's block rule must still fire on it) and must
/// come back byte-identical (#1104). `scan_only` is appended after the
/// collected slots and truncated off the masked reply before the apply
/// walk, so those texts are judged and never rewritten. Each text carries
/// whether it sits in the latest-turn window.
///
/// Without it the segment kinds — `bedrock`, `presidio`, `lakera`,
/// `aliyun_ai_guardrail`, `custom` — never saw thinking content at all on
/// `/v1/messages`: they answer `Allow` from `check_input_non_segment` by
/// design and take their real verdict from this pass, so a block policy on
/// any of them was bypassable by moving the text into a thinking block.
#[allow(clippy::too_many_arguments)]
pub async fn moderate_body_scanning(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aibp_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aibp_core::models::GuardrailMonitorHit>,
    scan_only: Vec<(String, bool)>,
    walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aibp_guardrails::GuardrailVerdict {
    moderate_body_inner(
        chain,
        dir,
        model,
        non_segment_verdict,
        counts_out,
        monitor_hits_out,
        scan_only,
        LocalSegments::Walk(Vec::new()),
        walk,
    )
    .await
}

/// [`moderate_body`] plus segments only the LOCAL pass judges — text the
/// walk cannot offer because no held body carries it: frames a held-back
/// stream excised and will never release (#1100), or a live-forwarded
/// stream's accumulated text. The `check_*_non_segment` text already
/// carries them for every other kind, and the remote segment pass never
/// saw them.
#[allow(clippy::too_many_arguments)]
pub async fn moderate_body_local_extra(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aibp_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aibp_core::models::GuardrailMonitorHit>,
    local_extra: Vec<aibp_guardrails::ScanSegment>,
    walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aibp_guardrails::GuardrailVerdict {
    moderate_body_inner(
        chain,
        dir,
        model,
        non_segment_verdict,
        counts_out,
        monitor_hits_out,
        Vec::new(),
        LocalSegments::Walk(local_extra),
        walk,
    )
    .await
}

/// [`moderate_body`] with the local pass judging `segments`, when given,
/// INSTEAD of what `walk` offers — for a live-forwarded stream, where the
/// walk can only offer the flattened text the remote pass has always
/// read, while the call site can rebuild the slots the buffered branch's
/// mask walker would rewrite.
#[allow(clippy::too_many_arguments)]
pub async fn moderate_body_local_given(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aibp_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aibp_core::models::GuardrailMonitorHit>,
    segments: Option<Vec<aibp_guardrails::ScanSegment>>,
    walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aibp_guardrails::GuardrailVerdict {
    moderate_body_inner(
        chain,
        dir,
        model,
        non_segment_verdict,
        counts_out,
        monitor_hits_out,
        Vec::new(),
        segments.map_or(LocalSegments::Walk(Vec::new()), LocalSegments::Given),
        walk,
    )
    .await
}

/// Where the local pass takes its segments from.
enum LocalSegments {
    /// The collect walk, plus these.
    Walk(Vec<aibp_guardrails::ScanSegment>),
    /// These alone.
    Given(Vec<aibp_guardrails::ScanSegment>),
}

#[allow(clippy::too_many_arguments)]
async fn moderate_body_inner(
    chain: &dyn Guardrail,
    dir: Direction,
    model: Option<&str>,
    non_segment_verdict: aibp_guardrails::GuardrailVerdict,
    counts_out: &mut RedactionCounts,
    monitor_hits_out: &mut Vec<aibp_core::models::GuardrailMonitorHit>,
    scan_only: Vec<(String, bool)>,
    local: LocalSegments,
    mut walk: impl FnMut(&dyn Guardrail) -> RedactionCounts,
) -> aibp_guardrails::GuardrailVerdict {
    use aibp_guardrails::{ScanSegment, SegmentRole};

    let has_local = chain.checks_local_segments();
    let remote = chain.moderates_segments();
    if non_segment_verdict.is_block() || !(has_local || remote) {
        return non_segment_verdict;
    }
    let collector = SegmentCollector::default();
    walk(&collector);
    let collected = collector.take();
    let mut verdict = non_segment_verdict;
    // Both passes run even with zero collected slots. "Nothing to scan" is
    // not "nothing to decide": a segment-moderating member may hold a
    // verdict that does not depend on the text (a `kind: custom` policy
    // script), and skipping the pass turned an operator's block rule into
    // a silent allow on any request whose scannable slots were all empty.
    // Every member that needs a remote call short-circuits empty input
    // itself (bedrock/lakera/presidio/aliyun all refuse empty content), so
    // consulting the chain here costs no provider round-trip.
    if has_local {
        let segments = match local {
            LocalSegments::Given(segments) => segments,
            LocalSegments::Walk(extra) => {
                let mut segments = collected.clone();
                segments.extend(scan_only.iter().map(|(text, in_latest_turn)| ScanSegment {
                    text: text.clone(),
                    role: SegmentRole::ScanOnly,
                    in_latest_turn: *in_latest_turn,
                }));
                segments.extend(extra);
                segments
            }
        };
        let (local_verdict, mut hits) = chain.check_local_segments(&segments, dir.is_input());
        monitor_hits_out.append(&mut hits);
        verdict = verdict.merged_with(local_verdict);
        if verdict.is_block() {
            return verdict;
        }
    }
    if !remote {
        return verdict;
    }
    let (mut texts, mut in_latest_turn): (Vec<String>, Vec<bool>) = collected
        .into_iter()
        .filter(|s| matches!(s.role, SegmentRole::Rewritable | SegmentRole::Echo))
        .map(|s| (s.text, s.in_latest_turn))
        .unzip();
    // Everything past here is judged but unwritable; the apply walk only
    // ever offers the first `writable` slots back.
    let writable = texts.len();
    for (text, in_turn) in scan_only {
        texts.push(text);
        in_latest_turn.push(in_turn);
    }
    let mut outcome = match dir {
        Direction::Input | Direction::InputHistory => {
            chain
                .moderate_input_segments_in_turn(&texts, &in_latest_turn, model)
                .await
        }
        Direction::Output | Direction::OutputEcho => chain.moderate_output_segments(&texts).await,
    };
    monitor_hits_out.append(&mut outcome.monitor_hits);
    if !outcome.verdict.is_block() {
        if let Some(mut masked) = outcome.masked {
            // Drop the scan-only tail. The applier is positional and the
            // walk offers only the first `writable` slots, so slots 0..n
            // land correctly either way — this is not what keeps the signed
            // block unwritten (the walk never offering it is). What it
            // buys: without it `warn_if_misaligned` fires on every request
            // that carries a thinking block, reporting a drift that did not
            // happen and training operators to ignore a real one.
            masked.truncate(writable);
            let applier = SegmentApplier::new(masked);
            // Marker counts are plumbing (see SEGMENT_APPLY_MARKER) —
            // discard them; the provider counts below are the real ones.
            let _ = walk(&applier);
            applier.warn_if_misaligned();
            merge_counts(counts_out, outcome.counts);
        }
    }
    verdict.merged_with(outcome.verdict)
}

/// Rewrite one owned text field in place. No-op (and no allocation) when
/// nothing matches.
fn apply_to_string(
    chain: &dyn Guardrail,
    dir: Direction,
    field: &mut String,
    counts: &mut RedactionCounts,
) {
    if field.is_empty() {
        return;
    }
    if let Some(r) = redact_str(chain, dir, field) {
        *field = r.text;
        merge_counts(counts, r.counts);
    }
}

/// Rewrite a `Value::String` in place (helper for JSON-tree walking).
fn apply_to_value_string(
    chain: &dyn Guardrail,
    dir: Direction,
    v: &mut Value,
    counts: &mut RedactionCounts,
) {
    if let Value::String(s) = v {
        if !s.is_empty() {
            if let Some(r) = redact_str(chain, dir, s) {
                *s = r.text;
                merge_counts(counts, r.counts);
            }
        }
    }
}

/// Recursively rewrite every string VALUE in a JSON tree (object values,
/// array elements). Keys and non-string scalars are untouched, so the
/// tree stays structurally valid — a phone number stored as a JSON number
/// is out of scope by design (rewriting it to a mask token would corrupt
/// the document). Each object key and each number is offered as a
/// [`aibp_guardrails::SegmentRole::Label`]: judged, never rewritten.
pub fn redact_value_strings(
    chain: &dyn Guardrail,
    dir: Direction,
    v: &mut Value,
    counts: &mut RedactionCounts,
) {
    match v {
        Value::String(_) => apply_to_value_string(chain, dir, v, counts),
        Value::Array(items) => {
            for item in items {
                redact_value_strings(chain, dir, item, counts);
            }
        }
        Value::Object(map) => {
            for (key, val) in map.iter_mut() {
                offer_unrewritable(chain, dir, key, aibp_guardrails::SegmentRole::Label);
                redact_value_strings(chain, dir, val, counts);
            }
        }
        Value::Number(n) => {
            offer_unrewritable(
                chain,
                dir,
                &n.to_string(),
                aibp_guardrails::SegmentRole::Label,
            );
        }
        _ => {}
    }
}

/// Mask-rewrite an already-assembled OUTPUT text buffer in place — the
/// content-capture accumulator a streaming hold-back path hands to
/// content-capturing exporters (#932 × AIBP-Cloud#947). The wire-side
/// SSE/chunk redaction rewrites only the held bytes released to the client;
/// the capture accumulator collects raw deltas, so without this the exported
/// content would carry PII the client never saw. Counts are deliberately
/// discarded — the wire-side redaction already tallied them, and tallying
/// the same matches again would double-count.
pub fn redact_captured_output(chain: &dyn Guardrail, text: &mut String) {
    let mut discard = RedactionCounts::new();
    apply_to_string(chain, Direction::Output, text, &mut discard);
}

/// Rewrite a JSON-*encoded* string (OpenAI `function.arguments`): parse,
/// walk the string values, re-serialise — so a mask token can't corrupt
/// the embedded document (e.g. a phone number as a JSON number value
/// stays untouched rather than becoming invalid JSON). Falls back to a
/// raw text rewrite when the payload doesn't parse (a provider emitted
/// malformed/partial args — best effort beats leaking).
pub fn redact_json_encoded(
    chain: &dyn Guardrail,
    dir: Direction,
    encoded: &mut String,
    counts: &mut RedactionCounts,
) {
    if encoded.is_empty() {
        return;
    }
    match serde_json::from_str::<Value>(encoded) {
        Ok(mut v) => {
            let mut local = RedactionCounts::new();
            redact_value_strings(chain, dir, &mut v, &mut local);
            if !local.is_empty() {
                if let Ok(s) = serde_json::to_string(&v) {
                    *encoded = s;
                    merge_counts(counts, local);
                }
            }
        }
        Err(_) => apply_to_string(chain, dir, encoded, counts),
    }
}

// ─── Request side ────────────────────────────────────────────────────────────

/// Mask the request messages of a normalised [`ChatFormat`] in place:
/// the flat `content` string and the `text` field of typed content
/// blocks — the same surface `check_input` scans (`message_scan_text`).
/// Tool-call arguments and replayed `reasoning_content` are covered too
/// (both reach the upstream verbatim through `extra`), and so are
/// unsigned reasoning content parts (a signed one is judged through
/// [`chat_signed_reasoning_texts`] instead and forwarded unchanged).
/// Returns the merged counts (empty = untouched).
///
/// This list and `message_scan_text`'s must stay equal: a slot the scan
/// reads but this does not is a Mask rule that reports a hit and then
/// dispatches the match unmasked.
pub fn redact_chat_format(chain: &dyn Guardrail, req: &mut ChatFormat) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    let window_from = chat_latest_turn_start(&req.messages);
    for (i, msg) in req.messages.iter_mut().enumerate() {
        let dir = Direction::input_window(i >= window_from && !msg.role.is_instruction());
        if let Some(content) = msg.content.as_mut() {
            apply_to_string(chain, dir, content, &mut counts);
        }
        if let Some(blocks) = msg.content_blocks.as_mut() {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(text) = block.get_mut("text") {
                        apply_to_value_string(chain, dir, text, &mut counts);
                    }
                }
                // Replayed reasoning written as a content part is masked
                // like `reasoning_content` below — unless a signature
                // covers it: that slot must reach the upstream
                // byte-identical, as a signed Anthropic `thinking` block
                // does (#1104), so it is judged through
                // `chat_signed_reasoning_texts` and never offered here.
                for slot in aibp_gateway::chat::reasoning_part_slots_mut(block) {
                    if !slot.signed {
                        apply_to_value_string(chain, dir, slot.text, &mut counts);
                    }
                }
            }
        }
        // History-replay tool calls: arguments travel to the upstream
        // verbatim through `extra`, so mask them like fresh content.
        if let Some(tool_calls) = msg.extra.get_mut("tool_calls") {
            redact_tool_call_arguments(chain, dir, tool_calls, &mut counts);
        }
        // Same reason for replayed reasoning: `reasoning_content` is the
        // canonical slot the provider overrides normalise every vendor
        // spelling onto, and it rides `extra` to the upstream untouched.
        // Nothing signs it on this wire, so masking it is safe.
        if let Some(reasoning @ Value::String(_)) = msg.extra.get_mut("reasoning_content") {
            apply_to_value_string(chain, dir, reasoning, &mut counts);
        }
    }
    counts
}

/// Index of the first message inside the latest-turn window: one past the
/// last assistant message, or 0 when the request carries none.
///
/// The wire-level half of `aibp_guardrails::latest_turn_view`, which
/// answers the same question for the CHECK pass over the parsed
/// `ChatFormat`. Both are pinned per protocol by the e2e cases — this one
/// has to exist separately because the mask walkers rewrite raw slots and
/// have no parsed view to index against.
fn chat_latest_turn_start(messages: &[aibp_gateway::ChatMessage]) -> usize {
    let answered = messages
        .iter()
        .rposition(|m| !m.role.is_instruction())
        .unwrap_or(0);
    messages[..answered]
        .iter()
        .rposition(|m| m.role == Role::Assistant)
        .map_or(0, |i| i + 1)
}

/// Mask `function.arguments` (JSON-encoded string) on each element of an
/// OpenAI-shaped `tool_calls` array. Names/ids are structural, not
/// content, and stay untouched; the name is still judged (scan-only).
fn redact_tool_call_arguments(
    chain: &dyn Guardrail,
    dir: Direction,
    tool_calls: &mut Value,
    counts: &mut RedactionCounts,
) {
    let Some(items) = tool_calls.as_array_mut() else {
        return;
    };
    for tc in items {
        offer_tool_name(chain, dir, tc.get("function").and_then(|f| f.get("name")));
        if let Some(Value::String(s)) = tc.get_mut("function").and_then(|f| f.get_mut("arguments"))
        {
            let mut owned = std::mem::take(s);
            redact_json_encoded(chain, dir, &mut owned, counts);
            *s = owned;
        }
    }
}

/// Mask an Anthropic-native `/v1/messages` request body in place:
/// `system` (string or text blocks) and `messages[].content` (string or
/// blocks — `text` blocks and nested `tool_result` content). `tool_use`
/// input objects in history are walked as JSON strings.
pub fn redact_anthropic_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    // The top-level `system` prompt is never in the window.
    if let Some(system) = body.get_mut("system") {
        redact_anthropic_content(chain, Direction::InputHistory, system, &mut counts);
    }
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        let window_from = anthropic_latest_turn_start(messages);
        for (i, msg) in messages.iter_mut().enumerate() {
            // A `role: "system"` entry is not in the Anthropic spec but
            // Claude Code sends it (#597); it is a system message wherever
            // it sits, so it stays out of the window like the field above.
            let is_system = msg.get("role").and_then(Value::as_str) == Some("system");
            let dir = Direction::input_window(i >= window_from && !is_system);
            if let Some(content) = msg.get_mut("content") {
                redact_anthropic_content(chain, dir, content, &mut counts);
            }
        }
    }
    counts
}

/// Index of the first `messages[]` entry inside the latest-turn window on
/// the Anthropic wire: one past the last `role: "assistant"` entry.
///
/// A tool-loop turn is an assistant message carrying `tool_use` blocks,
/// so the boundary lands where the parsed view puts it — the `tool_result`
/// blocks answering it ride the FINAL user message, which is in the window
/// whole. A TRAILING assistant message is a prefill and never closes the
/// window; see `aibp_guardrails::latest_turn_view`.
fn anthropic_latest_turn_start(messages: &[Value]) -> usize {
    let answered = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) != Some("system"))
        .unwrap_or(0);
    messages[..answered]
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .map_or(0, |i| i + 1)
}

/// Anthropic `content` is either a bare string or an array of typed
/// blocks. Rewrites `text` blocks, `tool_result` nested content, and
/// `tool_use` input objects; leaves image/document blocks alone.
///
/// **Deliberate exception to "no write-back channel means block".** A
/// `thinking` / `redacted_thinking` block is signed by the provider, so it
/// can be neither rewritten (the signature would no longer verify and the
/// upstream rejects the replayed turn) nor, per the ruling on #1104,
/// blocked. A mask-action hit inside one is FORWARDED UNCHANGED, for every
/// guardrail kind — including the kinds that otherwise turn an unmaskable
/// result into a blocking verdict.
///
/// Why refusing it buys nothing: the same bytes already left the gateway.
/// Generated reasoning is out of the OUTPUT scope by design, so this block
/// is one the gateway itself handed to the client, unmasked, on the
/// previous turn. Blocking the replay protects nothing that was not already
/// disclosed, and it denies service permanently, because a client following
/// Anthropic's extended-thinking protocol re-sends the block every turn.
///
/// BLOCK-action rules are unaffected and still fire on thinking content —
/// the scan reads it (`parse_inbound_request_for_scan`); only the mask has
/// nowhere to write.
fn redact_anthropic_content(
    chain: &dyn Guardrail,
    dir: Direction,
    content: &mut Value,
    counts: &mut RedactionCounts,
) {
    match content {
        Value::String(_) => apply_to_value_string(chain, dir, content, counts),
        Value::Array(blocks) => {
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(text) = block.get_mut("text") {
                            apply_to_value_string(chain, dir, text, counts);
                        }
                    }
                    Some("tool_result") => {
                        if let Some(inner) = block.get_mut("content") {
                            redact_anthropic_content(chain, dir, inner, counts);
                        }
                    }
                    Some("tool_use") => {
                        offer_tool_name(chain, dir, block.get("name"));
                        if let Some(input) = block.get_mut("input") {
                            redact_value_strings(chain, dir, input, counts);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// The text of every signed reasoning content part in a chat request, for
/// SCAN-ONLY submission to the segment pass ([`moderate_body_scanning`]) —
/// the chat-wire counterpart of [`anthropic_signed_reasoning_texts`], and
/// the slots [`redact_chat_format`] leaves unoffered.
///
/// Each text carries whether its message sits in the latest-turn window,
/// judged as [`redact_chat_format`] judges the slots it does offer.
pub fn chat_signed_reasoning_texts(req: &ChatFormat) -> Vec<(String, bool)> {
    let window_from = chat_latest_turn_start(&req.messages);
    req.messages
        .iter()
        .enumerate()
        .flat_map(|(i, m)| {
            let in_turn = i >= window_from && !m.role.is_instruction();
            m.content_blocks
                .iter()
                .flatten()
                .flat_map(aibp_gateway::chat::reasoning_part_slots)
                .filter(|slot| slot.signed && !slot.text.is_empty())
                .map(move |slot| (slot.text.to_owned(), in_turn))
        })
        .collect()
}

/// The plaintext of every signed reasoning block in an Anthropic request,
/// for SCAN-ONLY submission to the segment pass
/// ([`moderate_body_scanning`]).
///
/// Deliberately not part of `redact_anthropic_content`'s walk: that walk is
/// also the write-back path, and a signed `thinking` block must be
/// forwarded byte-identical (#1104). Collecting it here is what lets a
/// segment-moderating kind — `bedrock`, `presidio`, `lakera`,
/// `aliyun_ai_guardrail`, `custom` — judge the text without being handed a
/// slot it could rewrite.
///
/// `redacted_thinking` carries only provider ciphertext under `data`, so
/// there is no plaintext in it to screen.
///
/// Every text is marked outside the latest-turn window, as it always has
/// been on this route.
pub fn anthropic_signed_reasoning_texts(body: &Value) -> Vec<(String, bool)> {
    body.get("messages")
        .and_then(Value::as_array)
        .map(|msgs| {
            msgs.iter()
                .filter_map(|m| m.get("content").and_then(Value::as_array))
                .flatten()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("thinking"))
                .filter_map(|b| b.get("thinking").and_then(Value::as_str))
                .filter(|t| !t.is_empty())
                .map(|t| (t.to_owned(), false))
                .collect()
        })
        .unwrap_or_default()
}

/// Mask an Anthropic-native `/v1/messages` RESPONSE body in place (the
/// non-streaming passthrough JSON): top-level `content` blocks (`text` +
/// `tool_use` input). Server-tool blocks (`server_tool_use`,
/// `mcp_tool_use`, and the `*_tool_result` blocks) are not walked, so the
/// kinds judged by this walk (`keyword`, `pii`, and the segment-moderating
/// kinds) neither scan nor mask them; the block-only kinds that read the
/// serialized content in `messages.rs` still see them. The stream differs,
/// see [`redact_anthropic_sse`].
pub fn redact_anthropic_response(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_output() {
        return counts;
    }
    if let Some(content) = body.get_mut("content") {
        redact_anthropic_content(chain, Direction::Output, content, &mut counts);
    }
    counts
}

/// Mask a `/v1/responses` request body in place: `instructions` and
/// `input` (bare string, or item list whose `message` items carry
/// `content` as a string or `input_text` parts). Function-call outputs
/// replayed as `function_call_output` items are walked too.
pub fn redact_responses_request(chain: &dyn Guardrail, body: &mut Value) -> RedactionCounts {
    let mut counts = RedactionCounts::new();
    if !chain.redacts_input() {
        return counts;
    }
    // `instructions` is this API's system prompt — never in the window.
    if let Some(instructions) = body.get_mut("instructions") {
        apply_to_value_string(chain, Direction::InputHistory, instructions, &mut counts);
    }
    match body.get_mut("input") {
        // A bare-string `input` is the whole current turn.
        Some(v @ Value::String(_)) => {
            apply_to_value_string(chain, Direction::Input, v, &mut counts)
        }
        Some(Value::Array(items)) => {
            let window_from = responses_latest_turn_start(items);
            for (i, item) in items.iter_mut().enumerate() {
                let dir =
                    Direction::input_window(i >= window_from && !responses_item_is_system(item));
                redact_responses_item(chain, dir, item, &mut counts);
            }
        }
        _ => {}
    }
    counts
}

/// Index of the first `input[]` item inside the latest-turn window on the
/// Responses wire: one past the last assistant-side item.
///
/// Assistant-side is broader than `role: "assistant"` here, because this
/// API spells a model turn as a typed item with no role at all — see
/// [`responses_item_is_assistant`].
fn responses_latest_turn_start(items: &[Value]) -> usize {
    let answered = items
        .iter()
        .rposition(|i| !responses_item_is_system(i))
        .unwrap_or(0);
    items[..answered]
