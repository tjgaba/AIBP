//! The usage telemetry of a request whose caller hung up before the
//! response head was written (AIBP-Cloud#1571).
//!
//! Every endpoint emits its usage events from the tail of its own handler.
//! When the downstream client disconnects first, axum drops the handler
//! future and none of that code runs — the emission is continuation code,
//! and a dropped future has no continuation. The request then reached an
//! upstream, possibly spent a provider's tokens, and left no row in the
//! usage log at all, which is exactly the case an operator most needs to
//! see: the usual reason a caller gives up is a long time to first token.
//!
//! So the emission moves to the one thing cancellation cannot skip: `Drop`.
//! `ClientCancelGuard` hands what the request managed to resolve — see
//! [`crate::attribution`] — to [`emit`], which writes the same events the
//! handler would have:
//!
//! - one non-terminal event per attempt that had already FAILED, byte-for-
//!   byte what `emit_failed_attempts` would have written for it;
//! - one non-terminal event per ensemble sub-call that had returned and that
//!   no exit of the handler settled, with its tokens charged as the run
//!   would have charged them (`crate::chat::PendingEnsemble`);
//! - one terminal event for the request itself, `499` /
//!   `client_disconnected`, zero tokens and zero cost, naming the target
//!   that was in flight when the caller went away.
//!
//! Exactly one emitter ever speaks for a given request. The guard rides the
//! request from the middleware to the end of its response body and writes
//! the terminal event only where nothing else can (`crate::GuardPhase`): no
//! response head at all, or a head whose body was dropped before its first
//! poll — the window in which a streaming family's own `Drop` emitter does
//! not yet exist. Once the body has been polled, or once the handler has
//! emitted its own terminal event, the guard stays silent.
//!
//! Two things this path deliberately does NOT carry. A cancelled request's
//! events have no guardrail attribution (`applied_guardrails`,
//! `guardrail_enforced_hits`, `guardrail_scores`, the bypass reason): those
//! come off a chain each handler resolves for itself, with no chokepoint a
//! guard could read, and ten opt-in call sites is the drift this design
//! exists to avoid. And an attempt that had already SUCCEEDED is not
//! re-emitted: its token counts live in the handler's response processing,
//! not in the attempt record, so there is nothing to bill it with.
//!
//! An ensemble's returned sub-calls are the exception to both: the ensemble
//! publishes each one's accounting as it returns, together with the input-side
//! guardrail attribution its rows carry on every other path, so those rows
//! are re-emitted with their tokens and that attribution.

use aibp_obs::UsageEvent;

use crate::attribution::{CancelContext, Resolved};
use crate::client_ip::ClientContext;
use crate::state::ProxyState;
use crate::usage_attr::{self, ResolvedPk};

/// `error_message` of the terminal event, and of the access-log line that
/// goes out beside it — one sentence, the same on both, so a row in the
/// usage log can be joined to the line that explains it.
pub(crate) const CANCELLED_BEFORE_HEAD: &str =
    "client closed the request before the response head was written";

/// `error_message` of the mid-stream shape: the response head went out and
/// the caller left while the body was still streaming. Stamped at the
/// emission chokepoint rather than by each streaming family, so both 499
/// shapes speak one vocabulary (see [`usage_attr::emit_usage`]).
pub(crate) const CANCELLED_MID_STREAM: &str =
    "client closed the request while the response was streaming";

/// `error_message` of the third shape, between the other two: the handler
/// produced a response head and the caller went away before the body was
/// read even once.
///
/// It is its own phase because nothing else speaks for it. A streaming
/// family's own terminal emitter lives in a `Drop` guard built INSIDE the
/// stream's generator, and a generator first runs on the body's first poll
/// — so a body dropped before that emits neither the usage row nor the
/// access-log line its handler parked on the cell (AIBP-Cloud#1571). This
/// phase writes both, under this message.
pub(crate) const CANCELLED_BEFORE_BODY: &str =
    "client closed the request before the response body was streamed";

/// Which side of the response the caller left on. Chosen by the guard from
/// how far the request had got (`crate::GuardPhase`), and the only thing
/// that differs between the two records it can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// No response head was ever produced.
    BeforeHead,
    /// The head was produced; the body was never read.
    BeforeBody,
}

impl Phase {
    /// The `error_message` the terminal event carries, and the line's too —
    /// the line rides that event out of [`usage_attr::emit_usage`] on the
    /// body phase, and is built beside it on the head phase.
    pub(crate) fn message(self) -> &'static str {
        match self {
            Phase::BeforeHead => CANCELLED_BEFORE_HEAD,
            Phase::BeforeBody => CANCELLED_BEFORE_BODY,
        }
    }
}

/// Emit a cancelled request's usage events. Called once, from
/// `ClientCancelGuard::drop`.
