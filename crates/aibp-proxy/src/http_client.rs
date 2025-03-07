//! Shared `reqwest::Client` for direct HTTP calls (messages, audio, etc.).
//!
//! Initialised lazily once and reused across all calls so the connection
//! pool is shared and we don't pay TLS handshake cost on every request.
//! Connection-layer settings come from `aibp_gateway::upstream_http`, the
//! same source the provider bridges use — this client talks to the same
//! upstreams, so it must expire pooled connections on the same schedule.

use aibp_core::models::provider_key::UpstreamConnection;
use reqwest::Client;
use std::sync::OnceLock;

/// Returns the process-wide shared HTTP client.
pub fn client() -> &'static Client {
    static CLIENT: OnceLock<Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        aibp_gateway::client_builder()
            .build()
            .unwrap_or_else(|_| Client::new())
    })
}

/// The client for a call dispatched on behalf of one Provider Key.
///
/// Returns a clone of the shared client whenever the key sets no
/// connection override, which is every key that names neither a private
/// CA nor a resolution address — so the ordinary path keeps sharing one
/// connection pool.
///
/// Every typed passthrough surface goes through here rather than [`client`].
/// The raw tunnel uses [`raw_relay_client_for`], which applies the same
/// per-key connection rules while preserving encoded response bytes. A key
/// configured with a private CA, or with an upstream reachable only at a
/// fixed address, must reach every endpoint rather than only the surfaces
/// that run through a provider bridge.
pub fn client_for(conn: Option<&UpstreamConnection>) -> Client {
    aibp_gateway::upstream_tls::client_for_provider_key(client(), conn)
}

/// The client for a raw passthrough relay. Unlike [`client_for`], this opts
/// out of reqwest's transparent content decoders so provider error and binary
/// responses retain their encoded bytes and representation headers.
pub fn raw_relay_client_for(conn: Option<&UpstreamConnection>) -> Client {
    aibp_gateway::upstream_tls::raw_client_for_provider_key(conn)
}

#[cfg(test)]
mod tests {
    /// The passthrough surfaces are a family — `/v1/messages`,
    /// `/v1/responses`, `count_tokens`, rerank, audio, videos, the jobs
    /// surface, the raw tunnel — and a new one added on [`client`]
    /// instead of [`client_for`] fails in exactly one way: the Provider
