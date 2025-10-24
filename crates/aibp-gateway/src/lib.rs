//! aibp-gateway — the Hub-and-Bridge core.
//!
//! This crate holds the provider-agnostic primitives shared by every
//! `aibp-provider-*` crate and by the proxy router:
//!
//! - [`chat`] — normalised `ChatFormat`, `ChatMessage`, `ChatResponse`,
//!   streaming `ChatChunk`, and the usage/finish-reason taxonomy.
//! - [`bridge`] — the `Bridge` trait every provider implements, plus
//!   `BridgeContext` and typed `BridgeError` with stable HTTP status
//!   mapping.
//! - [`hub`] — a small registry keyed on [`aibp_core::models::Provider`]
//!   that dispatches `ChatFormat` to the right `Bridge`.
//! - [`sse`] — a provider-agnostic SSE line decoder. Bridges that stream
//!   over SSE feed it raw bytes and pull typed events back out.
//! - [`structured_output`] — the `response_format` translation pieces
//!   every bridge shares: the synthetic JSON tool and its reverse
//!   translation, the fake stream that carries it, and the two schema
//!   normalisations.
//! - [`credential`] — cache keys for credential-derived upstream tokens.
//! - [`upstream_http`] — connection-layer settings every provider client
//!   shares (connect timeout, TCP keepalive, pool expiry) plus the
//!   cause-chain rendering for transport errors.
//!
//! Request/response translation lives in the provider crates; this crate
//! owns only what all of them must agree on.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

#[cfg(feature = "aws")]
pub mod aws_auth;
pub mod bridge;
pub mod chat;
pub mod content_part;
pub mod credential;
pub mod dns_cache;
pub mod hub;
pub mod media_fetch;
pub mod response_tap;
pub mod sse;
pub mod ssrf;
pub mod structured_output;
pub mod tool_calls;
pub mod upstream_dial;
pub mod upstream_headers;
pub mod upstream_http;
pub mod upstream_tls;
pub mod url_cache;
