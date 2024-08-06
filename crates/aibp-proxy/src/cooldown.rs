//! Cooldown decision helper shared across every dispatch path.
//!
//! The proxy exposes more than one upstream endpoint family:
//!  - `/v1/chat/completions` (chat.rs)
//!  - `/v1/messages` (messages.rs — Anthropic-shape)
//!  - `/v1/responses` (responses.rs — OpenAI Responses API passthrough)
//!  - `/v1/audio/{speech,transcriptions,translations}` (audio.rs)
//!  - `/v1/rerank` (rerank.rs)
//!  - `/v1/systemone`, `/v1/decisions` (decisions.rs)
//!
//! Every one of those paths surfaces upstream failures as
//! [`BridgeError`]. The runtime-status layer (see [`crate::health`])
//! and the cross-request cooldown contract pinned by issue #264 apply
//! to **all** of them: a 401 from Anthropic via `/v1/messages` should
//! take that direct model out of rotation for the next request just
//! as a 401 via `/v1/chat/completions` does.
//!
//! This module owns the per-attempt cooldown decision. Each dispatch
//! path calls [`decide_cooldown`] after building a `BridgeError` and
//! before returning the error to the client. If a cooldown is
//! warranted, the caller hands the result to
//! [`crate::health::ModelRuntimeStatusTracker::mark_cooldown`].
//!
//! Keeping this logic in one place (rather than per-dispatch) is what
//! prevents the H-1 audit class of bug: a new dispatch path silently
//! forgets to cool down because the routing-loop in chat.rs is where
//! cooldown lived historically.

use std::time::Duration;

use aibp_core::CooldownConfig;
use aibp_gateway::BridgeError;

use crate::health::ModelRuntimeStatusTracker;

/// Decide whether a bridge error should trigger cooldown on the
/// failing direct model, and for how long.
///
/// Cooldown is **independent** of `is_retryable`. A 401 (auth failure)
/// is non-retryable — retrying the same target in the current request
/// is pointless — but it should still cooldown because every
/// subsequent request that lands on the same target will see the same
/// 401. Conversely, a transient timeout may be retryable AND should
/// also cooldown.
///
/// `Retry-After` from upstream is honored when `honor_retry_after`
/// is set (default true), clamped to `max_seconds`. A configured
/// `default_seconds: 0` is treated as "do not cool down on this
/// category" — matches the operator's likely intent of "disable
/// cooldown TTL" (M-2 audit on PR #268).
///
/// Cooldown itself is opt-in. A model with no `cooldown` block never
/// reaches the decision at all: it used to be handed a
/// `CooldownConfig::default()` whose `enabled` then read as `true`,
/// which is how every direct model nobody configured ended up cooling
/// down for 30s on a built-in status list while the console showed the
/// feature as disabled (AIBP-Cloud#1499). The knobs INSIDE an enabled
/// block keep their defaults — those are parameters of a feature the
/// operator opted into.
pub fn decide_cooldown(
    err: &BridgeError,
    cfg: Option<&CooldownConfig>,
) -> Option<(Duration, &'static str)> {
    let cfg = cfg?;
    if !cfg.is_enabled() {
        return None;
    }

    let default_secs = cfg.default_seconds_or_default();
    // A configured `default_seconds: 0` is a per-category disable.
    // The schema allows `minimum: 0` for this reason — operators that
    // want NO cooldown on any failure of this model set it to 0.
    if default_secs == 0 {
        return None;
    }

    let max = Duration::from_secs(cfg.max_seconds_or_default());
    let default_ttl = Duration::from_secs(default_secs);
    let clamp = |d: Duration| -> Duration { d.min(max) };

    match err {
        BridgeError::UpstreamStatus {
            status,
            retry_after,
            ..
        } => {
            let triggers = cfg.effective_trigger_statuses();
            if !triggers.contains(status) {
                return None;
            }
            let ttl = if cfg.honor_retry_after_or_default() {
                retry_after.map(clamp).unwrap_or(default_ttl)
            } else {
                default_ttl
            };
            Some((ttl, reason_for_status(*status)))
        }
        // In-band stream errors with an embedded status get the same
        // status-list gate as HTTP status errors (no Retry-After header
        // exists inside a stream, so the default TTL applies); a
        // status-less one is an unspecified provider fault and follows
        // the transport-error gate.
        BridgeError::UpstreamInBand {
            status: Some(status),
            ..
        } => {
            let triggers = cfg.effective_trigger_statuses();
            if !triggers.contains(status) {
                return None;
            }
            Some((default_ttl, reason_for_status(*status)))
