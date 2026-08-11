//! pgo-trainer — deterministic training-traffic generator for the PGO release
//! build (api7/aibp#967).
//!
//! One process, two roles:
//!
//! 1. **Mock upstream** — canned OpenAI / Anthropic dialect responses (JSON +
//!    SSE) on a local port; just enough surface for the gateway to dispatch
//!    every training shape against it. Streaming responses are written frame
//!    by frame over chunked transfer encoding so the gateway's SSE relay loop
//!    trains on incremental reads, not one buffered blob.
//! 2. **Load driver** — a fixed number of requests per shape through the
//!    gateway, on a small keep-alive HTTP/1.1 client pool. Deterministic by
//!    construction: fixed bodies, fixed counts, no randomness, no clocks in
//!    the payloads.
//!
//! A PGO profile is a union of hotness, not a traffic-mix replica: each shape
//! is driven in its own gateway process lifetime (see train.sh) and the
//! resulting `.profraw` files are merged. Missing an entire hot path is the
//! failure mode; skewed proportions are not (#967 measured the three-dialect
//! dilution at −1.09%).
//!
//! Std-only on purpose: the release Docker build compiles this tool right
//! before training, and a dependency-free build keeps that phase off the
//! network and off the workspace lockfile.
//!
//! Exit code 0 means every request of the shape succeeded. Anything else is
//! a training failure and MUST fail the calling pipeline — fail-closed, #967
//! hard gate 2. Never weaken a failure here into a warning.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// Frames per streaming response. Real LLM streams run tens to hundreds of
/// chunks; a 3-frame canned stream would leave the relay loop body lukewarm.
const STREAM_FRAMES: usize = 48;

/// Pause between streamed frames so the gateway sees separate reads instead
/// of one coalesced buffer. Kept tiny: it paces training, it does not
/// simulate latency.
const FRAME_PACING: Duration = Duration::from_millis(1);

/// Per-socket read timeout. Generous because the instrumented gateway runs
/// several times slower than a release build.
const READ_TIMEOUT: Duration = Duration::from_secs(60);

// ---- shapes -----------------------------------------------------------------

/// Byte-identical to `bench/onthebench/lib.sh` `DEFAULT_BODY` — the public
/// benchmark board's default workload. This shape is load-bearing for the
/// program's published numbers and must NEVER be removed or reworded.
const BOARD_BODY: &str =
    r#"{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":16}"#;

struct Shape {
    name: &'static str,
    path: &'static str,
    /// `None` = body built at runtime (the padded mid-size one).
    body: Option<&'static str>,
    anthropic_headers: bool,
}

/// The v1 training matrix (#967, extended at the 2026-08-13 scenario review):
/// 3 dialects × {stream, non-stream} + mid body + quota gate + native
/// anthropic passthrough + routing kind + embeddings. Error paths are
/// deliberately untrained — they are cold in production and PGO treating
/// them as cold is correct. Maintenance rule: this list mirrors the bench
/// suites; when the product grows a new hot path, add a shape in the same PR.
const SHAPES: &[Shape] = &[
    Shape {
        name: "chat-board",
        path: "/v1/chat/completions",
        body: Some(BOARD_BODY),
        anthropic_headers: false,
    },
    Shape {
        name: "chat-stream",
        path: "/v1/chat/completions",
        body: Some(
            r#"{"model":"gpt-4o-mini","stream":true,"messages":[{"role":"user","content":"hello"}],"max_tokens":64}"#,
        ),
        anthropic_headers: false,
    },
    Shape {
        name: "chat-mid",
        path: "/v1/chat/completions",
        body: None,
        anthropic_headers: false,
    },
    Shape {
        name: "bridge-messages",
        path: "/v1/messages",
        body: Some(
            r#"{"model":"gpt-4o-mini","max_tokens":32,"messages":[{"role":"user","content":"hello"}]}"#,
        ),
        anthropic_headers: true,
    },
    Shape {
        name: "bridge-messages-stream",
        path: "/v1/messages",
        body: Some(
            r#"{"model":"gpt-4o-mini","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hello"}]}"#,
        ),
        anthropic_headers: true,
    },
    Shape {
        name: "responses",
        path: "/v1/responses",
        body: Some(r#"{"model":"gpt-4o-mini","input":"hello"}"#),
        anthropic_headers: false,
    },
    Shape {
        name: "responses-stream",
        path: "/v1/responses",
        body: Some(r#"{"model":"gpt-4o-mini","input":"hello","stream":true}"#),
        anthropic_headers: false,
    },
    Shape {
        name: "chat-ratelimit",
        path: "/v1/chat/completions",
        body: Some(
            r#"{"model":"gpt-4o-mini-rl","messages":[{"role":"user","content":"hello"}],"max_tokens":16}"#,
        ),
        anthropic_headers: false,
    },
    Shape {
        name: "native-messages",
        path: "/v1/messages",
        body: Some(
            r#"{"model":"claude-pgo","max_tokens":32,"messages":[{"role":"user","content":"hello"}]}"#,
        ),
        anthropic_headers: true,
    },
    Shape {
        name: "native-messages-stream",
        path: "/v1/messages",
