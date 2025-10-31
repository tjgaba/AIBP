//! Upstream response headers an observability export asked for.
//!
//! An exporter may list `upstream_response_headers`; the values come off the
//! upstream's HTTP response, which only the code that sent the request ever
//! sees — a provider bridge, or a proxy route that talks to its upstream
//! itself. Each of those calls [`note_upstream_response`] right after the
//! response head arrives. The proxy installs one [`ResponseHeaderTap`] per
//! request (carrying the names the request's exporters want) and drains it
//! per attempt; outside such a scope the call is a no-op, which is what a
//! background poll or a gateway-initiated sub-call relies on.
//!
//! The provider's own request id is read off the same head whether or not
//! an exporter asked for any header: it is what a provider's support asks
//! for about a failed call, and an error response carries no body id.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// The longest value recorded per header, in characters.
const MAX_VALUE_CHARS: usize = 256;

/// The values of `names` on `headers`, keyed by name: repeated occurrences
/// joined with `", "` in arrival order, bytes decoded lossily as UTF-8,
/// control characters stripped and the result capped at 256 characters. A
/// header that is absent, or whose value strips to nothing, has no key.
/// Shared by the request-header and response-header captures so both follow
/// one rule.
pub fn capture_header_values(
    headers: &http::HeaderMap,
    names: &[String],
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for name in names {
        let joined = headers
            .get_all(name.as_str())
            .iter()
            .map(|v| String::from_utf8_lossy(v.as_bytes()))
            .collect::<Vec<_>>()
            .join(", ");
        let value: String = joined
            .chars()
            .filter(|c| !c.is_control())
            .take(MAX_VALUE_CHARS)
            .collect();
        if !value.is_empty() {
            out.insert(name.clone(), value);
        }
    }
    out
}

/// The headers a provider names its own request id in, in the order they
/// are preferred when a response carries more than one (Azure sends both
/// `x-request-id` and `apim-request-id`).
pub const PROVIDER_REQUEST_ID_HEADERS: &[&str] = &[
    "x-amzn-requestid",
    "x-request-id",
    "request-id",
    "x-ms-request-id",
    "apim-request-id",
    "x-goog-request-id",
    "cf-ray",
];

/// The provider's request id on `headers`, under the value rules of
/// [`capture_header_values`]; empty when none of
/// [`PROVIDER_REQUEST_ID_HEADERS`] carries one.
pub fn provider_request_id(headers: &http::HeaderMap) -> String {
    PROVIDER_REQUEST_ID_HEADERS
        .iter()
        .find_map(|name| {
            let value: String = headers
                .get(*name)?
                .to_str()
                .ok()?
                .chars()
                .filter(|c| !c.is_control())
                .take(MAX_VALUE_CHARS)
                .collect();
            let value = value.trim();
            (!value.is_empty()).then(|| value.to_string())
        })
        .unwrap_or_default()
}

/// What one upstream response head left for the request's telemetry.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UpstreamResponseCapture {
    /// The headers the request's exporters asked for.
    pub headers: BTreeMap<String, String>,
    /// See [`provider_request_id`].
    pub request_id: String,
}

impl UpstreamResponseCapture {
    pub fn is_empty(&self) -> bool {
        self.headers.is_empty() && self.request_id.is_empty()
    }
