//! Forwarding inbound client headers to an upstream.
//!
//! Four resources let an operator name headers that must reach the
//! upstream — `provider_key`'s `request.forward_client_headers`, and the
//! same field on `passthrough_route`, `mcp_server` and `a2a_agent` —
//! because the gateway fronts upstreams on four different surfaces and the
//! choice is made per upstream, never gateway-wide: the same deployment
//! reaches internal services that need the caller's own credentials and
//! claims AND public model providers that must never see them.
//!
//! The rule lives here rather than at each call site so every surface
//! answers "may this header be forwarded, and does the pattern name it"
//! the same way — the drift this repo's handler-family rule warns about.
//! The list above is that rule's own census: a new surface belongs in it,
//! or the next reader cannot tell which faces have been checked against a
//! change made here.
//!
//! ## What is blocked, and why only this much
//!
//! Two tiers, and both are deliberately narrow. An operator naming a
//! header on a specific upstream has made a decision about that upstream;
//! a list that second-guesses it just means the capability does not exist
//! for the deployments that need it most (an internal service behind the
//! gateway that authorizes on the end user's own `Authorization`).
//!
//! 1. [`header_forward_blocked`] — headers whose forwarding breaks the
//!    exchange itself ([`NON_FORWARDABLE_HEADERS`]: `host`, and RFC 9110
//!    §7.6.1 hop-by-hop headers, which describe the CALLER's connection and
//!    not the one the gateway opens), or forges a gateway assertion (the
//!    [`GATEWAY_HEADER_PREFIX`] namespace). Absolute, on every surface.
//! 2. [`client_header_forwardable`] — additionally, on the surfaces that
//!    rebuild the outbound message ([`NEVER_FORWARD_FROM_CLIENT`]), the
//!    headers that describe a body this gateway re-serializes or a response
//!    shape it parses. `/passthrough/*` relays the body verbatim and so
//!    does NOT apply this second tier.
//!
//! Credential slots — `authorization`, `x-api-key`, `api-key`,
//! `x-goog-api-key`, `proxy-authorization`, `cookie`, and the AWS SigV4
//! trio `x-amz-security-token` / `x-amz-date` / `x-amz-content-sha256` —
//! are in neither tier on purpose. Handing an internal upstream the end user's own credential,
//! in the slot that upstream already reads, is the capability's whole
//! point, and the surface that injects a gateway credential into the same
//! slot stands aside for it (see each dispatch site).

use http::{HeaderMap, HeaderName, HeaderValue};

use crate::wildcard::wildcard_matches;

/// Headers no configuration may put on an upstream request, on any surface.
///
/// Every entry describes the MESSAGE's transport rather than its content:
/// `host` selects which server the request reaches at all, and the rest are
/// RFC 9110 §7.6.1 hop-by-hop headers, which describe the connection the
/// CALLER opened to this gateway and not the one the gateway opens to the
/// upstream. Relaying either corrupts the exchange rather than changing who
/// the request claims to be from.
pub const NON_FORWARDABLE_HEADERS: &[&str] = &[
    "connection",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// Prefix of the gateway's own header namespace.
///
/// `x-aibp-request-id` and its siblings are assertions the gateway makes
/// about a request it handled. Forwarding a caller's copy would let the
/// caller forge them upstream, and would lose the assertion itself.
pub const GATEWAY_HEADER_PREFIX: &str = "x-aibp-";

/// The header a caller may carry its gateway credential in instead of
/// `authorization` / `x-api-key`. Never forwarded (it is in the
/// [`GATEWAY_HEADER_PREFIX`] namespace), and refused wherever a credential
/// slot is refused for capture or as a request-id source.
pub const GATEWAY_CREDENTIAL_HEADER: &str = "x-aibp-api-key";

/// The credential behind a `Bearer` authentication scheme, matching the
/// scheme name case-insensitively (RFC 7235 §2.1) and the credential as
/// written. `None` when `value` does not start with `Bearer `.
pub fn strip_bearer_scheme(value: &str) -> Option<&str> {
    const SCHEME: &str = "bearer ";
    value
        .get(..SCHEME.len())
        .filter(|scheme| scheme.eq_ignore_ascii_case(SCHEME))
        .map(|_| &value[SCHEME.len()..])
}

/// Client headers never forwarded by a surface that REBUILDS the outbound
/// message, on top of [`NON_FORWARDABLE_HEADERS`].
///
/// The content and negotiation entries describe a body this gateway
/// re-serializes and a response shape it parses, so relaying the caller's
/// copies would describe the wrong message. `set-cookie` is a response
/// header with no meaning on a request. `anthropic-version` selects the
/// wire format an Anthropic-shaped upstream answers in, which the gateway
/// then decodes — a caller's value there breaks the decode.
pub const NEVER_FORWARD_FROM_CLIENT: &[&str] = &[
    "accept",
    "accept-encoding",
    "anthropic-version",
    "content-encoding",
    "content-length",
    "content-type",
    "expect",
    "set-cookie",
];

/// Client header prefixes never forwarded by a surface that rebuilds the
/// outbound message.
///
/// `x-stainless-*` is the calling SDK's self-description; relaying one
/// SDK's version headers to a provider that reads them for its own SDK
/// breaks the call. Mainstream gateways exclude it from their forwarding
/// for the same reason.
pub const NEVER_FORWARD_FROM_CLIENT_PREFIXES: &[&str] = &["x-stainless-"];

/// Headers whose value is, or travels as part of, a caller credential.
///
/// Forwardable — an internal upstream reading the end user's own
/// credential in the slot it already reads is what this capability is for
/// — and the one set a forwarded value may DISPLACE a gateway-injected
/// header in. Everything else the gateway put on the request it put there
/// to make the exchange work, so a forward leaves it alone.
///
/// The `x-amz-*` trio is SigV4 material rather than a bearer token on its
/// own: `x-amz-security-token` IS a credential, and the other two are the
/// timestamp and body hash the signature is computed over, which is why
/// they belong to the same request's identity and are listed together.
/// A Bedrock upstream never sees a forwarded copy — its signer owns all
/// three and drops any supplied value — so what this entry governs is
/// every OTHER upstream, where relaying the caller's AWS session token
/// under a `"x-*"` glob would hand a third party a live AWS credential.
pub const CREDENTIAL_SLOT_HEADERS: &[&str] = &[
    "api-key",              // Azure OpenAI key
    "authorization",        // OpenAI / Anthropic / Vertex Bearer
