//! kind=semantic guardrail (AIBP-Cloud#1375) — embedding-similarity
//! screening against operator-supplied EXAMPLE texts.
//!
//! Detection-only: it blocks, never rewrites. Monitor-before-enforce
//! comes from the row's `enforcement_mode`, as with every other
//! detecting kind.
//!
//! Decision rule, per screened text:
//!
//! | condition                                              | verdict |
//! |--------------------------------------------------------|---------|
//! | best deny similarity ≥ `deny_threshold`                 | Block   |
//! | `allow_examples` non-empty, best allow < `allow_threshold` | Block |
//! | otherwise                                               | Allow   |
//!
//! **Deny wins over allow** — the industry-standard precedence, and the
//! only safe one: an allow example that happens to sit near a deny
//! example must not launder traffic past the deny list.
//!
//! The kind is direction-neutral. `hook_point` decides whether requests,
//! responses or both are screened, and the SAME example lists apply to
//! whichever hooks run; two directions needing different examples are
//! two guardrail rows. (Kong ships this as two plugins,
//! `ai-semantic-prompt-guard` and `ai-semantic-response-guard`, because
//! its plugin config has no hook selector; ours does.)
//!
//! Text selection differs deliberately from every other kind here.
//! The remote-API kinds CONCATENATE a request's messages into one blob,
//! because they bill and rate-limit per call. Concatenation is wrong for
//! a similarity judgement: cosine against a prototype falls as unrelated
//! text is appended, so a short attack buried in a long conversation
//! scores as noise. This kind therefore screens each message
//! SEPARATELY, newest first, up to `max_screened_texts`.
//!
//! Screening newest-first is what makes the cap safe rather than a hole:
//! chat clients resend the whole history every turn, so a message that
//! falls off the tail today was screened as the newest message of an
//! earlier request. The cap drops re-reads, not unread content. (The
//! upstream baseline screens ONLY the single newest user message and is
//! walked past by leading with a benign opener; screening the newest N
//! costs one batched call and closes that.)
//!
//! Embedding dispatch goes through [`GuardrailEmbedder`], injected by
//! the proxy — see its doc for why the call cannot be made from this
//! crate directly. Two calls per screened hook at most: one for the
//! example prototypes (cacheable, so a warm process pays it once per
//! example set) and one batching every candidate text.
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the
//! outer `Guardrail::fail_open` on the INPUT hook and the independent
//! `SemanticConfig::output_fail_open` on the OUTPUT hook.
//!
//! Both default to fail-CLOSED, so an embedding outage refuses the
//! request and the response alike rather than releasing text nothing
//! screened. An operator who would rather serve traffic than screen it
//! opts out per hook and per row — `fail_open: true` on the row for
//! requests, `output_fail_open: true` in the kind's config for
//! responses:
//!
//! | embedding dispatch      | `fail_open` | Verdict                              |
//! |-------------------------|-------------|--------------------------------------|
//! | scored, under threshold | n/a         | Allow                                |
//! | scored, over threshold  | n/a         | Block { reason }                     |
//! | model alias unresolved  | true        | Bypass { "semantic_embed_unresolved" } |
//! | timeout                 | true        | Bypass { "semantic_embed_timeout" }  |
//! | provider error          | true        | Bypass { "semantic_embed_upstream" } |
//! | any failure             | false       | Block { unavailable: <same tag> }    |
//!
//! Block reasons carry the matched EXAMPLE'S INDEX and the score, never
//! the screened text and never the example text (#153): a reason that
//! echoed either would let a caller enumerate the list by probing.
//!
//! An execution also reports its numbers as [`GuardrailScore`] summaries on
//! the request's telemetry — pass or block, enforce or monitor
//! (AIBP-Cloud#1467). A similarity policy is untunable without them: the
//! verdict says whether the threshold was crossed, and an operator whose
//! threshold is slightly too high sees only a guardrail that never fires.
//! The score sink is the request's [`GuardrailAuditLog`], bound per request
//! by the chain — see [`Guardrail::bind_score_log`].

use std::sync::Arc;
use std::time::Duration;

use aibp_core::best_similarity_by;
use aibp_core::models::{GuardrailHookPoint, GuardrailScore, SemanticConfig};
use aibp_gateway::{ChatFormat, ChatResponse, Role};
use async_trait::async_trait;

use crate::{
    EmbedError, EmbedFailure, Guardrail, GuardrailAuditLog, GuardrailEmbedder, GuardrailVerdict,
    StreamOutputPolicy,
};

/// Input-hook text selection: screen every message rather than only the
/// user's. Mirrors the `concatenate_all_content` option the remote kinds
/// expose, minus the concatenation this kind cannot use.
const TEXT_SOURCE_ALL: &str = "all_messages";

/// Everything the row configures, shared by every request. Split out so
/// binding the per-request score log costs two atomic bumps instead of
/// copying the example lists onto each request.
struct SemanticParams {
    embedder: Arc<dyn GuardrailEmbedder>,
    /// The configured (row) name — the identity the score entries carry.
    /// The kind's static `name()` is `"semantic"` for every row, which
    /// would make two rows' scores indistinguishable.
    row_name: String,
    /// The embedder as configured: the alias, plus the resource id when
    /// the row names its model that way. `embedding_model_identity` is
    /// what telemetry reports.
    embedding_model: String,
    embedding_model_id: Option<String>,
    /// What the failure log names when nothing resolved: the id when the
    /// row names its embedder by one, the alias otherwise. A SCORE never
    /// uses this — it carries the display name the embedder resolved,
    /// which is the model that actually produced the number.
    embedding_model_identity: String,
    deny_examples: Vec<String>,
    allow_examples: Vec<String>,
    deny_threshold: f32,
    allow_threshold: f32,
    timeout: Duration,
    max_screened_texts: usize,
    scan_all_messages: bool,
    hook_point: GuardrailHookPoint,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (default fail-closed).
    output_fail_open: bool,
    max_buffer_bytes: u64,
    on_buffer_exceeded_fail_open: bool,
}

pub struct SemanticGuardrail {
    cfg: Arc<SemanticParams>,
    /// Where this execution's [`GuardrailScore`] summaries go. `None` on the
    /// instance the index holds — that one is shared by every request and so
    /// can own no per-request state; the chain binds a clone carrying the
    /// request's log (see [`Guardrail::bind_score_log`]). A chain built
    /// without a log scores nothing, exactly as it audits nothing.
    scores: Option<Arc<GuardrailAuditLog>>,
}

impl SemanticGuardrail {
    /// Caller owns `row_name`, `hook_point` and `fail_open` (they live on
    /// the `Guardrail` row, not in the kind's config block).
    pub fn new(
        row_name: impl Into<String>,
        cfg: &SemanticConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        embedder: Arc<dyn GuardrailEmbedder>,
    ) -> Self {
        Self {
            cfg: Arc::new(SemanticParams {
                embedder,
                row_name: row_name.into(),
                embedding_model: cfg.embedding_model.clone(),
                embedding_model_id: cfg.embedding_model_id.clone(),
                embedding_model_identity: cfg
                    .embedding_model_id
                    .clone()
                    .unwrap_or_else(|| cfg.embedding_model.clone()),
                deny_examples: cfg.deny_examples.clone(),
                allow_examples: cfg.allow_examples.clone(),
                deny_threshold: cfg.deny_threshold,
                allow_threshold: cfg.allow_threshold,
                timeout: Duration::from_millis(cfg.timeout_ms),
                max_screened_texts: cfg.max_screened_texts as usize,
                scan_all_messages: cfg.text_source == TEXT_SOURCE_ALL,
                hook_point,
                fail_open,
                output_fail_open: cfg.output_fail_open,
                max_buffer_bytes: cfg.max_buffer_bytes,
                // Compare against the OPEN value, not the closed one: an
                // unrecognised string must land fail-closed.
                on_buffer_exceeded_fail_open: cfg.on_buffer_exceeded == "fail_open",
            }),
            scores: None,
        }
    }

    fn hook_enabled(&self, hook: GuardrailHookPoint) -> bool {
        self.cfg.hook_point == GuardrailHookPoint::Both || self.cfg.hook_point == hook
    }

    /// `true` when no example is configured at all. Such a row cannot
    /// reach a verdict, so it must not spend an embedding call finding
    /// that out on every request.
    fn screens_nothing(&self) -> bool {
        self.cfg.deny_examples.is_empty() && self.cfg.allow_examples.is_empty()
    }

    async fn screen(
        &self,
        texts: Vec<String>,
        fail_open: bool,
        hook: &'static str,
    ) -> GuardrailVerdict {
        if texts.is_empty() || self.screens_nothing() {
            return GuardrailVerdict::Allow;
        }

        // One prototype call (cacheable: the example set is config, fixed
        // for the row) and one candidate call. Deny examples come first
        // so the split below needs no second lookup.
        let mut prototypes = self.cfg.deny_examples.clone();
        prototypes.extend(self.cfg.allow_examples.iter().cloned());
        let started = std::time::Instant::now();
        let prototype_vecs = match self
            .cfg
            .embedder
            .embed(
                &self.cfg.embedding_model,
                self.cfg.embedding_model_id.as_deref(),
                &prototypes,
                true,
                self.cfg.timeout,
            )
            .await
        {
            Ok(v) if v.vectors.len() == prototypes.len() => v.vectors,
            Ok(v) => return self.on_failure(miscounted(v.model), started, fail_open),
            Err(failure) => return self.on_failure(failure, started, fail_open),
        };

        let started = std::time::Instant::now();
        let candidate_vecs = match self
            .cfg
            .embedder
            .embed(
                &self.cfg.embedding_model,
                self.cfg.embedding_model_id.as_deref(),
                &texts,
                false,
                self.cfg.timeout,
            )
            .await
        {
            Ok(v) if v.vectors.len() == texts.len() => v,
            Ok(v) => return self.on_failure(miscounted(v.model), started, fail_open),
            Err(failure) => return self.on_failure(failure, started, fail_open),
        };
        // The model that actually produced these numbers, by its current
        // display name — what a score has to carry, and what neither
        // spelling in the row reliably is.
        let scored_by = candidate_vecs.model;
        let candidate_vecs = candidate_vecs.vectors;

        let (deny_vecs, allow_vecs) = prototype_vecs.split_at(self.cfg.deny_examples.len());

        // The closest call in each direction, across the texts actually
        // judged. The verdict loop still stops at the first refusal — the
        // candidate batch is embedded up front, so scoring the rest would
        // cost no upstream call, but reporting a text the guardrail never
        // consulted would misstate what it did.
        let mut deny_peak: Option<(usize, f32)> = None;
        let mut allow_trough: Option<(usize, f32)> = None;
        let mut verdict = GuardrailVerdict::Allow;

        for candidate in &candidate_vecs {
            let scored = self.judge(candidate, deny_vecs, allow_vecs);
            if let Some((i, score)) = scored.deny {
                if deny_peak.is_none_or(|(_, peak)| score > peak) {
                    deny_peak = Some((i, score));
                }
            }
            if let Some((i, score)) = scored.allow {
                if allow_trough.is_none_or(|(_, trough)| score < trough) {
                    allow_trough = Some((i, score));
                }
            }
            if let Some(refusal) = scored.verdict {
                verdict = refusal;
                break;
            }
        }

        self.report(hook, "deny", self.cfg.deny_threshold, deny_peak, &scored_by);
        self.report(
            hook,
            "allow",
            self.cfg.allow_threshold,
            allow_trough,
            &scored_by,
        );
        verdict
    }

    /// Hand one direction's summary to the request's score log. A `None`
    /// extreme means the direction was never scored — an empty example
    /// list, or a deny refusal that short-circuited before the allow gate —
    /// and reports nothing rather than a fabricated zero.
    fn report(
        &self,
        hook: &'static str,
        direction: &'static str,
        threshold: f32,
        extreme: Option<(usize, f32)>,
        scored_by: &str,
    ) {
        let (Some(log), Some((index, score))) = (self.scores.as_ref(), extreme) else {
            return;
        };
        log.record_score(GuardrailScore {
            guardrail_name: self.cfg.row_name.clone(),
            hook: hook.to_owned(),
            direction: direction.to_owned(),
            score,
            threshold,
            matched: score >= threshold,
            top_example_index: index as u32,
            embedding_model: scored_by.to_owned(),
        });
    }

    /// Score ONE candidate against both lists.
    fn judge(
        &self,
        candidate: &[f32],
        deny_vecs: &[Vec<f32>],
        allow_vecs: &[Vec<f32>],
    ) -> JudgedCandidate {
        // Deny first, unconditionally: a text matching both lists is
        // refused, never laundered by its allow score.
        let mut judged = JudgedCandidate {
            deny: closest(candidate, deny_vecs),
            ..Default::default()
        };
        if let Some((index, score)) = judged.deny {
            if score >= self.cfg.deny_threshold {
                judged.verdict = Some(GuardrailVerdict::block(format!(
                    "semantic deny example #{index} matched (similarity {score:.3} \
                     >= threshold {:.3})",
                    self.cfg.deny_threshold
                )));
                return judged;
            }
        }

        if !allow_vecs.is_empty() {
            judged.allow = closest(candidate, allow_vecs);
            // An empty prototype set is impossible here, so the
            // `unwrap_or` is only a total-function guard.
            let best = judged.allow.map_or(f32::NEG_INFINITY, |(_, score)| score);
            if best < self.cfg.allow_threshold {
                judged.verdict = Some(GuardrailVerdict::block(format!(
                    "no semantic allow example matched (best similarity {best:.3} \
                     < threshold {:.3})",
                    self.cfg.allow_threshold
                )));
            }
        }
        judged
    }

    /// `started` is when the failed embedding call was made.
    fn on_failure(
        &self,
        failure: EmbedError,
        started: std::time::Instant,
        fail_open: bool,
    ) -> GuardrailVerdict {
        let tag = failure.failure.as_str();
        tracing::warn!(
            guardrail_name = %self.cfg.row_name,
            embedding_model = %failure
