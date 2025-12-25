//! Per-resource cache of parsed upstream endpoint URLs.
//!
//! Every bridge dispatch used to rebuild its endpoint URL per request —
//! base resolution (trim + suffix scan + allocation), a `format!`, and a
//! full `Url` parse inside reqwest's `IntoUrl` when the request builder
//! receives a string. The URL is a pure function of the owning resource's
//! configuration and the endpoint, so it is parsed once here and handed
//! back as a cloned `Url` — which reqwest accepts by value without
//! re-parsing.
//!
//! Correctness model: a cached row stores the *fingerprint* of the inputs
//! the URL was built from (the raw `api_base` plus whatever else the
//! bridge derives the URL from). A hit whose fingerprint differs from the
//! caller's current inputs rebuilds, so an edited resource takes effect on
//! the next request with no invalidation hook. A resource id names one
//! etcd resource, so a deleted-and-recreated resource either reuses the id
//! (fingerprint decides) or leaves a dead row behind (bounded by
//! [`MAX_RESOURCES`]).
//!
//! Two row shapes, because two kinds of URL exist:
//!
//! - **Per endpoint** ([`cached_endpoint_url`]) — the URL depends only on
//!   the resource's configuration. One row per endpoint.
//! - **Per endpoint and upstream model** ([`cached_model_endpoint_url`]) —
//!   the URL embeds the upstream model id, as the Vertex model path and the
//!   Azure deployment segment do. These *must* use the model-keyed form:
//!   folding the model into the fingerprint instead would give one row per
//!   endpoint that every model in turn invalidates, so a key serving more
//!   than one model would miss and rebuild on every request — worse than
//!   not caching at all.

use dashmap::DashMap;
use reqwest::Url;
use std::sync::{Arc, OnceLock};

/// Outer map: resource id → that resource's endpoint URLs. Two levels so
/// the hit path looks up by `&str` (no per-request key allocation).
type Cache = DashMap<String, Arc<EndpointRows>>;

/// One resource's rows, keyed by the endpoint literal or, for
/// model-dependent URLs, by `endpoint \x1f upstream_model`.
type EndpointRows = DashMap<Box<str>, CachedUrl>;

static URL_CACHE: OnceLock<Cache> = OnceLock::new();

struct CachedUrl {
    /// The inputs this URL was built from; compared on every hit.
    fingerprint: Box<[Box<str>]>,
    url: Url,
}

/// Joins the endpoint and the upstream model into one row key. A control
/// byte no upstream model id contains, so two (endpoint, model) pairs
/// cannot collide on one row; a model that does contain it skips the
/// cache rather than risk aliasing.
const KEY_SEP: char = '\x1f';

/// Upper bound on distinct resource ids the cache will hold. Rows for
/// deleted resources are never individually evicted (matching the TLS
/// client cache's model); this cap turns unbounded admin-churn growth
/// into a full reset, after which live resources re-parse once each.
const MAX_RESOURCES: usize = 8192;

/// Upper bound on rows for one resource. Endpoints are a fixed literal
/// set, but the model-keyed rows scale with the models configured against
/// one Provider Key, so this bounds the worst case the same way.
const MAX_ROWS_PER_RESOURCE: usize = 1024;

/// A ready-to-post endpoint URL.
#[derive(Clone, Debug)]
pub enum EndpointUrl {
    /// Parsed once (possibly cached); reqwest takes `Url` by value
    /// without re-parsing.
    Parsed(Url),
    /// The built string failed to parse. Handed back verbatim so the
    /// request builder produces exactly the error it always produced
    /// for a malformed `api_base`; never cached.
    Unparsed(String),
}

impl EndpointUrl {
    /// Start a POST to this URL on `client`.
    pub fn post_on(self, client: &reqwest::Client) -> reqwest::RequestBuilder {
        match self {
            Self::Parsed(url) => client.post(url),
            Self::Unparsed(raw) => client.post(raw),
        }
    }
}

/// Resolve the parsed URL for (`resource_id`, `endpoint`), building it
/// with `build` only on the first request or after the resource's
/// configuration changed.
///
/// - `endpoint` must be a bridge-namespaced literal (e.g.
///   `"openai/chat"`) so two bridges can never collide on one resource.
/// - `fingerprint` is every raw input the URL is derived from — the
///   `api_base` and, where applicable, the vendor, the project, the
///   region. An input left out is an edit the cache will not notice.
/// - An empty `resource_id` (contexts built without snapshot ids, e.g.
///   tests) bypasses the cache entirely.
/// - `build` errors pass through untouched; nothing is cached on error.
pub fn cached_endpoint_url<E>(
    resource_id: &str,
    endpoint: &'static str,
    fingerprint: &[&str],
    build: impl FnOnce() -> Result<String, E>,
) -> Result<EndpointUrl, E> {
    let Some(rows) = rows_for(resource_id) else {
        return Ok(parse_or_raw(build()?));
    };
    resolve(&rows, endpoint, fingerprint, build)
}

/// [`cached_endpoint_url`] for a URL that also embeds the request's
/// upstream model id — a Vertex `publishers/…/models/<model>:method`
/// path, an Azure `deployments/<deployment>/…` segment.
///
/// `upstream_model` is the operator-configured upstream id
/// (`model.model_name`), not a caller-supplied string, so the row set is
/// bounded by the configuration rather than by traffic.
pub fn cached_model_endpoint_url<E>(
    resource_id: &str,
    endpoint: &'static str,
    upstream_model: &str,
    fingerprint: &[&str],
    build: impl FnOnce() -> Result<String, E>,
) -> Result<EndpointUrl, E> {
    let Some(rows) = rows_for(resource_id) else {
        return Ok(parse_or_raw(build()?));
    };
    if upstream_model.contains(KEY_SEP) {
        // Cannot be keyed without risking a collision with another
        // (endpoint, model) pair. Same URL, uncached.
        return Ok(parse_or_raw(build()?));
    }
    // Taken out of the cell rather than borrowed across `resolve`: a
    // future `build` closure that reaches back into this cache would
    // otherwise panic on the re-borrow, in the request path. Taking
    // leaves an empty `String` behind, so a re-entrant call allocates
    // its own buffer and this one is put back afterwards.
    let mut buf = ROW_KEY.with(|cell| cell.take());
    buf.clear();
    buf.push_str(endpoint);
    buf.push(KEY_SEP);
    buf.push_str(upstream_model);
    let resolved = resolve(&rows, &buf, fingerprint, build);
    ROW_KEY.with(|cell| cell.replace(buf));
    resolved
}

thread_local! {
    /// Reused row-key buffer, so the model-keyed hit path allocates
    /// nothing; only a miss allocates the stored `Box<str>`.
    static ROW_KEY: std::cell::RefCell<String> =
        const { std::cell::RefCell::new(String::new()) };
}
