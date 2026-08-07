//! AWS Bedrock Runtime request/response wire shapes.
//!
//! **Skeleton:** only the constants the bridge needs to sketch the
//! per-publisher dispatch path. Real per-publisher request bodies
//! (Anthropic Messages with `anthropic_version` in body, Titan's
//! `inputText`, Llama's `prompt`, Converse for Nova, etc.) plus AWS
//! event-stream framing for streaming land in follow-up D7.x PRs.

/// Header names AWS SigV4 v4 signing owns. These headers MUST NOT be
/// settable via `default_headers` — the bridge's SigV4 signer
/// computes them per-request from the canonical request, and an
/// operator-supplied override would invalidate the signature.
///
/// Unlike every other upstream, where naming a credential slot is the
/// point of `default_headers` / `forward_client_headers`, these are
/// DERIVED by the signer from the request it signs — a configured value
/// authenticates nobody here. `filtered_extra_headers` drops them with a
/// warning rather than letting the first-wins interceptor swallow them.
pub(crate) fn reserved_sigv4_headers() -> &'static [&'static str] {
    &[
        // SigV4 canonical headers — the signer computes / derives all of
        // these. Any operator override would either get overwritten
        // (best case) or break the signature (worst case).
        "authorization",
        "x-amz-date",
        "x-amz-content-sha256",
        "x-amz-security-token",
        "x-amz-target",
        // Bedrock-specific: the response-stream content-type is a
        // wire-shape gate (binary event-stream vs JSON). An override
        // injecting the wrong value would break stream parsing.
        "x-amzn-bedrock-accept",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
