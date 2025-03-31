//! End-of-stream output-guardrail observation for the live-forward
//! streaming paths (AIBP-Cloud#1010).
//!
//! A live-forwarded stream has already put its bytes on the wire, so an
//! output-hook chain can no longer block it — which is exactly why only
//! the chains that *can't* block reach here: a block-capable chain
//! resolves to a hold-back [`aibp_guardrails::StreamOutputPolicy`] and
//! takes its endpoint's buffered branch instead. What remains is the
//! monitor-only chain, whose whole purpose is to observe without changing
//! delivery — so it must still get its scan, and must never hold the
//! stream back to get it.
//!
//! Shared by `/v1/responses` (#808) and the streamed audio transcription
//! relay (#998); both assemble the response text as it streams and hand
//! it here once the upstream ends.

use std::sync::Arc;

use aibp_gateway::{ChatMessage, ChatResponse, FinishReason, UsageStats};

/// Build the minimal internal `ChatResponse` an output guardrail needs to
/// scan: the assistant text in `message.content`. Only the text is read by
/// `check_output` (via `guardrail_output_text`); the other fields are
/// placeholders and never reach the client.
pub(crate) fn synth_chat_response(model: &str, text: String) -> ChatResponse {
    ChatResponse {
        logprobs: None,
        more_choices: Vec::new(),
        id: String::new(),
        model: model.to_string(),
        message: ChatMessage::assistant(text),
        finish_reason: FinishReason::Stop,
        usage: UsageStats::default(),
        service_tier: None,
    }
}

/// End-of-stream output observation for a live-forward path. Reachable
/// only when the output-hook chain's resolved streaming policy is
/// `EndOfStreamCheck` — today that is exactly the monitor-only chains,
/// which can never block. Runs the same two-phase scan as the buffered
/// branch (blob check + segment pass) so would-block / would-mask hits
/// reach telemetry; the bytes are already on the wire, so a `Block`
/// verdict (unreachable for monitor members) is logged, not enforced.
pub(crate) struct EosOutputScan {
    chain: Arc<aibp_guardrails::GuardrailChain>,
    upstream_model: String,
}

impl EosOutputScan {
    pub(crate) fn new(
        chain: Arc<aibp_guardrails::GuardrailChain>,
        upstream_model: String,
    ) -> Self {
        Self {
            chain,
            upstream_model,
        }
    }

    /// `local_segments` are the slots the buffered branch's mask walker
    /// would rewrite, when the caller can rebuild them; the local kinds
