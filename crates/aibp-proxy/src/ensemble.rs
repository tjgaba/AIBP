//! Ensemble executor — fan a chat request out to a panel of models in
//! parallel, then synthesize one answer via a judge model.
//!
//! This module is the pure orchestration core. It is parameterized over a
//! [`ModelCaller`] so the fan-out / min-responses / synthesis logic is
//! unit-testable without real bridges or a network. The proxy dispatch
//! layer (`chat.rs`) supplies the production caller that resolves a model
//! `display_name` to its Bridge + ProviderKey and emits per-sub-call usage.
//!
//! Shape of one ensemble request:
//! 1. Build a per-member [`ChatFormat`] (the member's `temperature`/`seed`
//!    override the request's, which is what makes self-ensemble produce
//!    diverse answers) and dispatch every member concurrently.
//! 2. Keep the successful responses; require at least
//!    [`EnsembleConfig::min_responses_or_default`] of them, else error.
//! 3. Ask the judge model to synthesize a single answer from the labeled
//!    candidate answers, at a fixed low temperature.
//!
//! Retrying a transient sub-call failure — panel member or judge alike — is
//! the [`ModelCaller`]'s job, using that member model's own retry budget.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::future::join_all;

use aibp_core::models::{EnsembleConfig, Judge, PanelMember};
use aibp_core::AibpSnapshot;
use aibp_gateway::bridge::BridgeError;
use aibp_gateway::chat::{ChatFormat, ChatMessage, ChatResponse, Role, UsageStats};

use crate::state::ProxyState;

/// Fixed judge sampling temperature. The judge runs cool for stable
/// synthesis; this is intentionally not operator-configurable in v1.
const JUDGE_TEMPERATURE: f64 = 0.2;

/// Per-candidate text cap (bytes) fed to the judge. Bounds the synthesis
/// prompt so a panel of N long answers cannot overflow the judge's
/// context window; oversized answers are truncated, not dropped.
const MAX_CANDIDATE_BYTES: usize = 8 * 1024;

/// Default synthesis instructions. Filled with the original request and
/// the neutrally-labeled candidate answers, then sent to the judge as a
/// single user message. Operators can override the whole template via
/// `Judge.synthesis_prompt` (it must carry the two `{...}` placeholders).
const DEFAULT_SYNTHESIS_TEMPLATE: &str = "You are the synthesis step of a multi-model answer pipeline. You are given the user's original request and several independent candidate answers to it.

Your job: produce the single best possible answer to the user's ORIGINAL request.

Use the candidates as evidence, not as text to copy:
- Identify where they agree — treat consensus as likely reliable.
- Identify where they contradict — resolve it by reasoning about which is correct and why; do not just take the majority.
- Keep unique, correct, well-supported insights that only one candidate raised.
- Discard claims that are unsupported, internally inconsistent, or look hallucinated, even if several candidates share them.

Output rules (strict):
- Respond ONLY with the final answer to the user's request — no meta-commentary.
- Do NOT mention that multiple models, candidates, or a panel were involved.
- Do NOT name or attribute any candidate (\"Answer 1 says...\", model names, etc.).
- Write in the SAME language as the user's original request.
- Match the format the user asked for (code, list, prose, length).

User's original request:
{original_request}

Candidate answers:
{labeled_candidates}";

/// Dispatches one resolved chat request to a model by its `display_name`.
/// The production impl resolves the name to a Bridge + ProviderKey and
/// calls `Bridge::chat`; tests supply a scripted mock.
#[derive(Debug)]
pub struct ModelCallOutcome {
    pub response: ChatResponse,
    pub effective_usage: UsageStats,
    pub usage_estimated: bool,
}

/// A failed sub-call: the bridge error the caller is answered with, and
/// whether the gateway refused the call on the model's own rate limit before
/// dispatching it.
#[derive(Debug)]
pub struct CallError {
    pub source: BridgeError,
    pub rate_limited: bool,
}

impl From<BridgeError> for CallError {
    fn from(source: BridgeError) -> Self {
        Self {
            source,
            rate_limited: false,
        }
    }
}

#[async_trait]
pub trait ModelCaller: Send + Sync {
    /// `req` builds the sub-call's request. It is called once per upstream
    /// attempt and the result handed to the bridge by value, so a panel
    /// member's copy of the caller's request is not held across the
    /// upstream wait — the member's wire body is its only copy then.
    async fn call(
        &self,
        target: &str,
        req: &RequestBuilder<'_>,
    ) -> Result<ModelCallOutcome, CallError>;
}

/// Builds one sub-call's request on demand; see [`ModelCaller::call`].
pub type RequestBuilder<'a> = dyn Fn() -> ChatFormat + Send + Sync + 'a;

/// Production [`ModelCaller`] used by the chat dispatch layer. Resolves
/// a panel/judge member's `display_name` to its Bridge + ProviderKey
/// from the live snapshot and dispatches a single non-streaming
/// `Bridge::chat`. Borrows everything it needs for the duration of one
/// ensemble run, so it holds no owned state of its own.
pub(crate) struct ProxyModelCaller<'a> {
    pub state: &'a ProxyState,
    /// Caller identity — the per-member quota gate needs the identity
    /// dimensions for conditional policy rows (AIBP-Cloud#892).
    pub auth: &'a crate::auth::AuthenticatedKey,
    pub snapshot: &'a AibpSnapshot,
    pub request_id: &'a str,
    /// The originating request's context. Member calls are dispatched on
    /// the caller's behalf, so they carry the same caller identity and
    /// forwardable client headers as a single-upstream dispatch would.
    pub client: &'a crate::client_ip::ClientContext,
    /// The ensemble entry the caller addressed, so per-member policy
    /// matching sees the {member, parent} pair (AIBP-Cloud#1267).
    pub routing_parent: crate::quota::RoutingParent<'a>,
}

#[async_trait]
impl ModelCaller for ProxyModelCaller<'_> {
    async fn call(
        &self,
        target: &str,
        req: &RequestBuilder<'_>,
    ) -> Result<ModelCallOutcome, CallError> {
        // Members run concurrently, outside the attempt windows the
        // upstream clock and the response-header tap key on; say so rather
        // than report their time as the gateway's.
        crate::attribution::note_upstream_wait_unmeasured();
        // Resolve the member's display_name against the live snapshot.
        // A missing entry is a misconfigured ensemble (a panel/judge name
        // that no longer points at a real Model) → 400 InvalidUpstreamConfig.
        // The member's display_name is operator-internal config; keep it in
        // server logs but out of the client-visible `error.message` (a
        // misconfigured judge surfaces its bridge error to the caller).
        let entry = self.snapshot.models.get_by_name(target).ok_or_else(|| {
            tracing::warn!(member = %target, "ensemble member references an unknown model");
            BridgeError::InvalidUpstreamConfig(
                "ensemble member references an unknown model".to_string(),
            )
        })?;
        let model = &entry.value;

        // ProviderKey + Bridge resolution mirrors the direct-dispatch path.
        // `resolve_provider_key` yields a `ProxyError` whose message embeds
        // the member's `display_name` + `provider_key_id`. For a misconfigured
        // judge that error reaches the client envelope verbatim (judge err →
        // EnsembleError::Judge → ProxyError::Bridge → transparent), so redact
        // it the same way as the get_by_name path: detail to server logs only.
        let pk_entry = crate::dispatch::resolve_provider_key(self.snapshot, model).map_err(|e| {
            tracing::warn!(member = %target, error = %e, "ensemble member provider key unresolved");
            BridgeError::InvalidUpstreamConfig(
                "ensemble member has an unresolved provider key".to_string(),
            )
        })?;
        // A member whose provider key's budget is exhausted is a failed
        // member; for the judge, a failed ensemble.
        if let Err(err) =
            crate::budget::gate(self.state, self.snapshot).check_provider_key(&pk_entry.id)
        {
            tracing::warn!(member = %target, error = %err, "ensemble sub-call refused by its provider key's budget");
            return Err(CallError::from(BridgeError::upstream_status(
                err.status().as_u16(),
                err.to_string(),
            )));
        }
        let bridge =
            crate::dispatch::resolve_bridge(&self.state.hub, &pk_entry.value).ok_or_else(|| {
                tracing::warn!(member = %target, "ensemble member has no registered bridge");
                BridgeError::Config("ensemble member has no registered bridge".to_string())
            })?;

        // Per-member request deadline from the member Model's own `timeout`.
        let mut ctx = crate::dispatch::bridge_ctx(
            self.request_id,
            &entry.id,
            Arc::new(model.clone()),
            &pk_entry.id,
            Arc::new(pk_entry.value.clone()),
            Some(self.client),
        );
        if let Some(deadline) =
            crate::routing::effective_timeouts(model, None, self.state.default_timeouts).request
        {
            ctx = ctx.with_deadline(deadline);
        }

        // Enforce THIS member's own model rate limit before the sub-call and
        // bill its own tokens after (#620). The request-level layers (api_key
        // / team / member) are already reserved on the entry alias; here we add
        // only the member's `model:` layer + model-scope policies. A member
        // that exceeds its own limit becomes a failed sub-call: the panel drops
        // it toward `min_responses`, and the judge surfaces it as a 429 judge
        // failure. An unlimited member reserves nothing (zero overhead).
        let reservation = crate::quota::reserve_model_only(
            self.state,
            self.snapshot,
            self.auth,
            target,
            &entry.id,
            model,
            Some(self.routing_parent),
        )
        .await
        .map_err(|e| {
            // Client-visible message stays generic; the cause
            // (which layer / which policy fired) goes to the
            // logs so an operator can attribute the throttled
            // member.
            tracing::warn!(member = %target, error = %e, "ensemble sub-call rate limited");
            CallError {
                source: BridgeError::upstream_status(
                    429,
                    "rate limit exceeded for an ensemble sub-call",
                ),
                rate_limited: true,
            }
        })?;

        // On a bridge error the reservation drops here → concurrency slots
        // release and no tokens are counted. On success we commit the member's
        // own token cost to its model bucket.
        //
        // Retries use the MEMBER model's own budget, so a flaky panel member
        // is absorbed instead of silently shrinking the panel toward
        // `min_responses`. The reservation is deliberately outside the retry
        // loop (one sub-call bills once, however many attempts it took), and
        // `ctx`'s deadline is per attempt while the ensemble's own
        // `config.timeout()` — applied by the caller — remains the ceiling on
        // the whole attempt sequence.
        let response = crate::routing::retrying_dispatch(self.state, model, "ensemble", || {
            let attempt_req = req();
            let upstream_req = match crate::effort_mapping::chat_request(&attempt_req, model) {
                std::borrow::Cow::Owned(mapped) => mapped,
                std::borrow::Cow::Borrowed(_) => attempt_req,
            };
            bridge.chat_cow(std::borrow::Cow::Owned(upstream_req), &ctx)
        })
        .await?;
        let effective = crate::chat::effective_subcall_usage(
            req,
            model.upstream_model().unwrap_or(target),
            &response.usage,
            &crate::chat::estimation_output_text(&response),
        );
        reservation
            .commit_tokens(u64::from(effective.usage.total_tokens))
            .await;
