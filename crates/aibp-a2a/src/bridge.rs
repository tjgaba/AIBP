//! The upstream A2A client, behind the [`A2aBridge`] trait.
//!
//! A bridge targets one upstream agent and exposes just the two operations the
//! gateway needs in this first cut: fetch the agent's card, and forward a
//! JSON-RPC request to it. Aggregating bridges behind the downstream-facing
//! `/a2a/<agent>` endpoint, agent-card URL rewriting, and wiring into the
//! shared guardrail/quota pipeline come in later steps — this layer only proves
//! a governed tunnel to one real upstream.
//!
//! The upstream credential is held here on the gateway side and is never
//! exposed to the calling client, which presents only its AIBP key.
//!
//! Wire references (verified against the A2A specification):
//! - Agent card discovery: the RFC 8615 well-known URI
//!   `https://{domain}/.well-known/agent-card.json`. The spec resolves it at the
//!   origin, but real deployments also publish it under the agent's own path
//!   prefix, so both bases are tried — see [`HttpBridge::agent_card_urls`].
//!   <https://a2a-protocol.org/latest/topics/agent-discovery/>
//! - Every request announces the wire version it speaks in the `A2A-Version`
//!   header; an agent that receives none must assume `0.3`. The version is
//!   pinned per agent on the `A2aAgent` resource.
//! - `message/send` is a JSON-RPC 2.0 method whose envelope differs between the
//!   A2A 0.3 and 1.0 wire formats. This bridge forwards the caller's request
//!   verbatim and does not translate between versions, so the method name and
//!   body shape are the caller's concern, not this layer's.
//!   <https://a2a-protocol.org/latest/topics/life-of-a-task/>

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use aibp_core::{A2aAgent, A2aAuthType, A2aProtocolVersion};
use async_trait::async_trait;
use futures::StreamExt;
use http::{HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};

use crate::error::A2aError;

/// Default deadline for a single upstream operation (card fetch or send).
/// reqwest has no default request timeout, so without this a hung or slow
/// upstream pins the gateway request task indefinitely. Overridable per
/// upstream via the `A2aAgent.timeout_ms` field.
pub const DEFAULT_UPSTREAM_TIMEOUT: Duration = Duration::from_secs(30);

/// Header carrying the gateway-held key for `api_key` upstream auth.
const API_KEY_HEADER: &str = "x-api-key";

/// Header naming the A2A wire version the client speaks. The spec requires a
/// client to send it on every request and requires an agent to read an absent
/// value as `0.3`, so an unlabelled call to a 1.0 agent is not merely untidy —
/// the agent answers `VersionNotSupportedError` and the call never lands.
const VERSION_HEADER: &str = "A2A-Version";

/// Well-known agent-card paths, current spec first. RFC 8615 resolves a
/// well-known URI at the origin, but platforms that multiplex tenants under a
/// path prefix publish the card relative to the agent's own path instead, so
/// each of these is tried against both bases — see [`HttpBridge::agent_card_urls`].
const AGENT_CARD_PATHS: [&str; 2] = ["/.well-known/agent-card.json", "/.well-known/agent.json"];

/// Content type of an A2A streaming response, asked for on every streaming call.
const SSE_CONTENT_TYPE: &str = "text/event-stream";

/// Hard cap on a SINGLE buffered SSE event. A stream has no total size — a task
/// may push updates for hours — so the cap is per event: it bounds how much an
/// upstream can accumulate without ever emitting the blank line that ends an
/// event, which is the only way a streaming reader can be made to grow without
/// limit.
const MAX_SSE_EVENT_BYTES: usize = aibp_gateway::sse::MAX_SSE_FRAME_BYTES;

/// Hard cap on an upstream response body the gateway will buffer. A registered
/// agent is semi-trusted, but a compromised or misbehaving one must not be able
/// to OOM the gateway with a multi-gigabyte (or unbounded streaming) response.
/// Generous for a JSON-RPC task result; a per-agent override can be added later.
const MAX_UPSTREAM_BODY_BYTES: usize = 16 * 1024 * 1024;

/// The shared outbound HTTP client. Built once (a `reqwest::Client` is a
/// connection-pool handle — cloning is cheap and shares the pool) so every
/// upstream call reuses connections instead of standing up a fresh pool + TLS
/// handshake per request.
///
/// Redirects are refused: the data plane runs inside the customer's VPC, and a
/// compromised or MITM'd upstream returning `302 Location: http://169.254.169.254/…`
/// (or a loopback address) would otherwise turn the gateway into an SSRF pivot.
/// A legitimate A2A agent does not redirect its JSON-RPC endpoint or card. This
/// mirrors the MCP OAuth client, which refuses redirects for the same reason.
fn shared_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            aibp_gateway::client_builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("reqwest client (redirect-disabled) builds")
        })
        .clone()
}

/// Read an upstream response body, refusing anything larger than
/// [`MAX_UPSTREAM_BODY_BYTES`]. An honestly-declared oversized `Content-Length`
/// is rejected up front; a lying or absent length (including a never-ending
/// stream) is caught as chunks accumulate, so the buffer can never exceed the
/// cap regardless of what the upstream claims.
async fn read_capped(resp: reqwest::Response) -> Result<Vec<u8>, A2aError> {
    if let Some(len) = resp.content_length() {
        if len > MAX_UPSTREAM_BODY_BYTES as u64 {
            return Err(A2aError::Request(format!(
                "upstream response too large: {len} bytes"
            )));
        }
    }
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| A2aError::Request(e.to_string()))?;
        if buf.len() + chunk.len() > MAX_UPSTREAM_BODY_BYTES {
            return Err(A2aError::Request(
                "upstream response exceeded size cap".to_string(),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// How the gateway authenticates to an upstream A2A agent. The credential is
/// held here on the gateway side and is never exposed to the calling client —
/// the client presents only its AIBP key.
#[derive(Clone)]
pub enum A2aAuth {
    /// No upstream auth — the agent is reachable as-is.
    None,
    /// Send `Authorization: Bearer <token>` on every upstream request. The
    /// token is the raw value, without the `Bearer ` prefix.
    Bearer(String),
    /// Send `x-api-key: <key>` on every upstream request.
    ApiKey(String),
}

// Hand-written so the gateway-held credential never lands in logs via `{:?}`.
// This crate is the credential holder; a derived `Debug` would print the token
// in plaintext the moment any caller logs an upstream.
impl std::fmt::Debug for A2aAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            A2aAuth::None => f.write_str("None"),
            A2aAuth::Bearer(_) => f.write_str("Bearer(***redacted***)"),
            A2aAuth::ApiKey(_) => f.write_str("ApiKey(***redacted***)"),
        }
    }
}

/// Connection parameters for a single upstream A2A agent.
#[derive(Clone)]
pub struct A2aUpstream {
    /// The agent's A2A service endpoint, where JSON-RPC requests are sent, e.g.
    /// `https://agents.example.com/a2a`. The agent card is discovered at the
    /// well-known paths relative to this URL, then to its origin.
    pub url: String,
    /// Upstream authentication, held gateway-side.
    pub auth: A2aAuth,
    /// The wire version this agent speaks, announced to it on every request in
    /// the `A2A-Version` header.
    pub protocol_version: A2aProtocolVersion,
    /// Per-operation deadline. Defaults to [`DEFAULT_UPSTREAM_TIMEOUT`].
    pub timeout: Duration,
}

// Manual so a `Bearer` token cannot leak through `A2aUpstream`'s `Debug`
// (delegates to the redacting `A2aAuth` impl above).
impl std::fmt::Debug for A2aUpstream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("A2aUpstream")
            .field("url", &self.url)
            .field("auth", &self.auth)
            .field("protocol_version", &self.protocol_version)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Warn — once per (agent, url) per process — when a credentialed agent is
/// reached over cleartext HTTP: the gateway-held secret travels unencrypted
/// on every call. Same posture as the MCP registry's warning (#879): a
/// warning, never a rejection, and no request-behavior change. Deduped
/// because the upstream is rebuilt per request. The scheme check mirrors
/// the URL parser (lowercased scheme, leading whitespace stripped).
fn warn_cleartext_credential(agent: &A2aAgent) {
    use std::sync::{Mutex, OnceLock};
    static WARNED: OnceLock<Mutex<std::collections::HashSet<(String, String)>>> = OnceLock::new();
    if agent.auth_type == A2aAuthType::None {
        return;
    }
    let cleartext = agent
        .url
        .trim_start()
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"));
    if !cleartext {
        return;
    }
    let mut warned = WARNED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if warned.insert((agent.name.clone(), agent.url.clone())) {
        tracing::warn!(
            agent = %agent.name,
            url = %agent.url,
            "the gateway-held A2A agent credential is sent over cleartext http; anyone \
             on the network path can read it — serve this agent over https"
        );
    }
}

/// Header slots the A2A protocol itself owns on this hop.
///
/// `a2a-version` is the gateway's OWN announcement of the wire version the
/// agent is pinned to in `protocol_version`, and the agent reads it to pick
/// the envelope shape it answers in. A caller's copy relayed alongside would
/// let the caller override that pin — the agent would answer in a format the
/// operator did not configure, or refuse the call outright — so it is refused
/// however broad the pattern is.
pub const A2A_PROTOCOL_HEADERS: &[&str] = &["a2a-version"];

/// The inbound client headers `agent` forwards out of `client_headers`.
///
/// `None` — a gateway operation with no calling request behind it — forwards
/// nothing.
pub fn forwarded_client_headers(
    agent: &A2aAgent,
    client_headers: Option<&http::HeaderMap>,
) -> Vec<(HeaderName, HeaderValue)> {
    let Some(client) = client_headers else {
        return Vec::new();
    };
    aibp_core::resolve_forwarded_client_headers(
        &agent.forward_client_headers,
        client,
        A2A_PROTOCOL_HEADERS,
    )
}
