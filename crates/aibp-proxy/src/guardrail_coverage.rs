//! A census of the input guardrail chain over every surface
//! [`crate::build_router`] mounts.
//!
//! This exists because the same defect kept landing on one sibling at a
//! time. `/v1/messages/count_tokens` shipped with no chain at all; `/mcp`
//! consulted the chain only when a `tools/call` happened to carry text;
//! `/v1/audio/*` and `/v1/images/edits` only when a `prompt` part happened
//! to be present; `/a2a` never. Each was invisible because the test that
//! was supposed to cover the family restated a hand-written list of
//! endpoints, and a list nobody updates agrees with itself forever.
//!
//! So nothing here is hand-listed. [`mounted_surfaces`] reads the routing
//! table out of `lib.rs` itself, and [`POSTURE`] must classify exactly
//! that set — mount a route without saying what it owes an operator's
//! guardrail chain and `posture_covers_every_mounted_surface` fails. A
//! surface classified [`Posture::Enforced`] must also carry a request
//! fixture, and `enforced_surfaces_refuse_a_blocking_guardrail` drives
//! each one through the real router against a guardrail that blocks
//! unconditionally. Nothing short of an actual refusal passes.
//!
//! The blocking guardrail is a `kind: custom` script, deliberately: it is
//! the one kind whose verdict does not depend on the text, so it is the
//! only one that can tell "the chain ran and decided" apart from "the
//! chain found nothing to match". That distinction is the whole bug class.

use std::collections::BTreeSet;
use std::sync::Arc;

use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AibpSnapshot, ApiKey, ProxyConfig, ResourceEntry};
use aibp_obs::{UsageEvent, UsageSink};
use axum::body::Body;
use axum::http::Request;
use tower::ServiceExt;

/// The source of the routing table. Parsed rather than duplicated so a new
/// `.route(...)` cannot slip past this file.
const ROUTER_SRC: &str = include_str!("lib.rs");

/// What a mounted surface owes an operator's INPUT guardrail chain.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Posture {
    /// Caller-authored content reaches an upstream here, so the chain runs
    /// and can refuse the request before the upstream is contacted. Every
    /// such surface is driven for real below.
    Enforced,
    /// The chain runs, but the surface cannot be exercised through a
    /// `oneshot` against the router. Carries why, and where it is covered.
    EnforcedNotDrivableInCrate(&'static str),
    /// Nothing a caller authored reaches an upstream, so there is nothing
    /// for an input hook to screen. Carries why.
    NoUpstreamContent(&'static str),
    /// Caller-authored content DOES reach an upstream here and the chain
    /// does not run over it. Carries why, and where the screening this
    /// surface needs is tracked, so the next person reading the census can
    /// tell a deliberate gap from an oversight without reading the handler.
    Unscreened(&'static str),
}

/// Every surface `build_router` mounts, and its posture. The set of keys is
/// checked against the parsed routing table, so this cannot silently fall
/// behind the router.
pub(crate) const POSTURE: &[(&str, Posture)] = &[
    // --- liveness / discovery: no caller content leaves the gateway -----
    ("/livez", Posture::NoUpstreamContent("liveness probe")),
    ("/readyz", Posture::NoUpstreamContent("readiness probe")),
    (
        "/v1/models",
        Posture::NoUpstreamContent("lists the gateway's own snapshot; contacts no upstream"),
    ),
    (
        "/.well-known/oauth-protected-resource",
        Posture::NoUpstreamContent("RFC 9728 metadata served by the gateway itself"),
    ),
    (
        "/.well-known/oauth-protected-resource/mcp",
        Posture::NoUpstreamContent("RFC 9728 metadata served by the gateway itself"),
    ),
    (
        "/a2a/:agent/.well-known/agent-card.json",
        Posture::NoUpstreamContent(
            "serves the agent's card with the URL rewritten; no caller body",
        ),
    ),
    // --- reads of a job/asset the caller already created ----------------
    (
        "/v1/videos/:id",
        Posture::NoUpstreamContent("polls a job by id; the prompt was screened at creation"),
    ),
    (
        "/v1/videos/:id/content",
        Posture::NoUpstreamContent("fetches a rendered asset by id; carries no caller text"),
    ),
    (
        "/v1/files/:id",
        Posture::NoUpstreamContent("GET/DELETE by id; carries no caller text"),
    ),
    (
        "/v1/files/:id/content",
        Posture::NoUpstreamContent("downloads by id; carries no caller text"),
    ),
    (
        "/v1/batches/:id",
        Posture::NoUpstreamContent("GET by id; carries no caller text"),
    ),
    (
        "/v1/batches/:id/cancel",
        Posture::NoUpstreamContent("cancels by id; carries no caller text"),
    ),
    (
        "/v1/fine_tuning/jobs/:id",
        Posture::NoUpstreamContent("GET by id; carries no caller text"),
    ),
    (
        "/v1/fine_tuning/jobs/:id/cancel",
        Posture::NoUpstreamContent("cancels by id; carries no caller text"),
    ),
    // --- content-bearing surfaces --------------------------------------
    ("/v1/chat/completions", Posture::Enforced),
    ("/v1/completions", Posture::Enforced),
    ("/v1/embeddings", Posture::Enforced),
    ("/v1/images/generations", Posture::Enforced),
    ("/v1/images/edits", Posture::Enforced),
    ("/v1/messages", Posture::Enforced),
    ("/v1/messages/count_tokens", Posture::Enforced),
    ("/v1/rerank", Posture::Enforced),
    (
        "/v1/systemone",
        Posture::Unscreened(
            "product decision: attached guardrails do not run on the decision endpoints and \
             nothing is redacted there, the same posture the reference gateway takes. Not a gap \
             to close without a new decision.",
        ),
    ),
    (
        "/v1/decisions",
        Posture::Unscreened(
            "product decision: attached guardrails do not run on the decision endpoints and \
             nothing is redacted there, the same posture the reference gateway takes. Not a gap \
             to close without a new decision.",
        ),
    ),
    ("/v1/responses", Posture::Enforced),
    ("/v1/audio/transcriptions", Posture::Enforced),
    ("/v1/audio/translations", Posture::Enforced),
    ("/v1/audio/speech", Posture::Enforced),
    ("/v1/videos", Posture::Enforced),
    ("/mcp", Posture::Enforced),
    ("/mcp/", Posture::Enforced),
    ("/mcp/:server", Posture::Enforced),
    ("/a2a/:agent", Posture::Enforced),
    (
        "/v1/realtime",
        Posture::EnforcedNotDrivableInCrate(
            "WebSocket upgrade; the per-frame scan (realtime.rs `guardrail_block_event`) needs a \
             live socket. Covered by the realtime e2e suite.",
        ),
    ),
    (
        "/v1/files",
        Posture::Unscreened(
            "an uploaded file is a batch of independent requests, not one message: a whole-blob \
             scan answers with a single verdict over decoded JSON syntax and can rewrite nothing. \
             Screening it per record, through the ordinary request chain, is #1120.",
        ),
    ),
    ("/v1/batches", Posture::Enforced),
    ("/v1/fine_tuning/jobs", Posture::Enforced),
    (
        FALLBACK_SURFACE,
        Posture::EnforcedNotDrivableInCrate(
            "`passthrough_route::entry`; a passthrough route matches on a configured path prefix \
             or Host, so there is no fixed path to drive here. Covered by \
             passthrough-guardrail-e2e.",
        ),
    ),
];

