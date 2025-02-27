//! Cross-handler guard for one invariant: when a guardrail refuses a
//! request, the request's terminal `UsageEvent` says so.
//!
//! `UsageEvent::guardrail_blocked` is not decorative. cp-api indexes it
//! (`idx_dpmgr_usage_events_env_blocked`) and the dashboard's Logs
//! "Guardrail blocks" view is the exact predicate `guardrail_blocked =
//! true`, so a refusal emitted without it is a 422 the caller definitely
//! saw and the operator cannot find. The failure mode is worse than a
//! missing row: the request IS in the unfiltered feed, so the Blocked view
//! coming back empty reads as "the gateway logged no guardrail activity",
//! which is how AIBP-Cloud#1428 was reported.
//!
//! The flag was set on `/v1/chat/completions` and `/mcp` and nowhere else.
//! Every other handler builds its failure event through a different
//! emitter — `usage_attr::build_error_usage_event` for the single-attempt
//! family, `responses::emit_zero_token_event` and
//! `messages::emit_anthropic_usage_event` for the two retrying ones — and
//! each left the field at its `false` default. So this file drives the
//! surfaces themselves rather than any one emitter: an emitter test would
//! have passed for chat while nine siblings were wrong.
//!
//! Each surface is driven twice against the same keyword guardrail — once
//! with the blocking literal in the field a caller writes, once without.
//! The second run is what makes the first mean anything: these fixtures
//! point at a dead upstream, so a clean request fails too, and a flag that
//! merely tracked "the request failed" would pass the blocked run and fail
//! the clean one.
//!
//! The list below is hand-written, and AIBP-Cloud#1435 is what a
//! hand-written list costs: `/v1/messages/count_tokens` gained the chain
//! and the flag in the same release, was not on it, and emitted no usage
//! event at all. So the "no surface may be missing" half now lives in
//! `guardrail_coverage`, whose set is parsed out of the router — add a
//! route and it is checked whether or not anyone edits a list. What stays
//! here is what that census cannot express: the CLEAN control above, which
//! needs a text-dependent guardrail rather than the census's unconditional
//! script, and `/passthrough/byo`, which needs a configured route prefix
//! the census snapshot does not carry.

use std::sync::Arc;

use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AibpSnapshot, ApiKey, ProxyConfig, ResourceEntry};
use aibp_obs::{UsageEvent, UsageSink};
use axum::body::Body;
use axum::http::Request;
use tower::ServiceExt;

/// The literal the guardrail row below refuses.
const BLOCK: &str = "BLOCKME";
const CALLER: &str = "sk-caller";
/// SHA-256 of `CALLER`.
const CALLER_HASH: &str = "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891";
const PK_ID: &str = "11111111-1111-1111-1111-111111111111";
const ANTHROPIC_PK_ID: &str = "22222222-2222-2222-2222-222222222222";

/// A port nothing listens on, so a request that gets past the guardrail
/// gate fails at the network instead of hanging. That failure is the point
/// of the clean run: it produces an error event whose flag must stay false.
const DEAD_UPSTREAM: &str = "http://127.0.0.1:1";

fn cfg() -> ProxyConfig {
    ProxyConfig {
        addr: "127.0.0.1:0".into(),
        request_body_limit_bytes: 1_048_576,
        real_ip: Default::default(),
        request_id: Default::default(),
        url_rewrites: Vec::new(),
        expose_debug_headers: false,
        tls: None,
        listeners: Vec::new(),
        thread_per_core: None,
        workers: None,
    }
}

fn snapshot() -> AibpSnapshot {
    let snap = AibpSnapshot::new();

    let key: ApiKey = serde_json::from_value(serde_json::json!({
        "key_hash": CALLER_HASH,
        "allowed_models": ["*"],
        "allowed_routes": ["*"],
        "allowed_agents": ["*"],
    }))
    .expect("valid api key");
    snap.apikeys.insert(ResourceEntry::new("ak-1", key, 1));

    for (id, name, provider, adapter, base) in [
        (
            PK_ID,
            "openai-up",
            "openai",
            "openai",
            format!("{DEAD_UPSTREAM}/v1"),
        ),
        (
            ANTHROPIC_PK_ID,
            "anthropic-up",
            "anthropic",
            "anthropic",
            DEAD_UPSTREAM.to_string(),
        ),
    ] {
