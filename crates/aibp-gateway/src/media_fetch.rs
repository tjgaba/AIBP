//! Downloading a chat request's media URL for an upstream that cannot read
//! the URL itself, so the bytes can travel inline instead.
//!
//! The URL is the caller's, and the download runs from inside the
//! operator's network, so each hop goes through `outbound.ssrf_protection`
//! ([`crate::ssrf`]); redirects are followed by hand so every hop passes
//! the same check. Otherwise it is an ordinary upstream request: the
//! environment proxies and `upstream.tls` certificate verification apply,
//! but never the upstream client identity.

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use base64::Engine as _;
use futures::StreamExt;
use reqwest::{header, Url};
use tokio::time::Instant;

use crate::bridge::{BridgeContext, BridgeError};
use crate::chat::{ChatFormat, Role};
use crate::content_part::{
    display_uri, mime_type_from_path, normalize_mime_type, parse_part, ContentPart, Media,
    MediaSource,
};
use crate::ssrf::{Refusal, Route, SsrfProtection};

/// Attempts per URL on a timeout or transport failure. An HTTP error
/// status is an answer and is not retried.
const MAX_ATTEMPTS: u32 = 3;
const MAX_REDIRECTS: usize = 10;
const RETRY_BACKOFF: Duration = Duration::from_millis(100);
/// Downloads of one request in flight at once.
const MAX_CONCURRENT: usize = 8;

/// `upstream.media_fetch`, parsed once at boot.
#[derive(Debug, Clone)]
pub struct MediaFetchSettings {
    enabled: bool,
    max_bytes: u64,
    /// `outbound.ssrf_protection`, which every hop goes through.
    ssrf: SsrfProtection,
    /// `proxy.request_body_limit_bytes`: the inbound body and everything
    /// downloaded for the request share it. `0` is no limit.
    request_body_limit_bytes: usize,
}

impl MediaFetchSettings {
    pub fn new(cfg: &aibp_core::config::MediaFetchConfig, ssrf: SsrfProtection) -> Self {
        Self {
            enabled: cfg.enabled,
            max_bytes: cfg.max_bytes,
            ssrf,
            request_body_limit_bytes: 0,
        }
    }
}

static SETTINGS: OnceLock<MediaFetchSettings> = OnceLock::new();

/// Install `upstream.media_fetch`, with `proxy.request_body_limit_bytes`
/// as the per-request total. Called once during boot, after
/// [`crate::ssrf::init`].
pub fn init(cfg: &aibp_core::config::MediaFetchConfig, request_body_limit_bytes: usize) {
    let mut settings = MediaFetchSettings::new(cfg, crate::ssrf::settings().clone());
    settings.request_body_limit_bytes = request_body_limit_bytes;
    let _ = SETTINGS.set(settings);
}

/// What one request may still hold: its inbound body plus every byte
/// downloaded for it, against `proxy.request_body_limit_bytes`.
struct RequestBudget {
    inbound: usize,
    used: AtomicUsize,
    limit: usize,
}

impl RequestBudget {
    fn new(inbound: usize, limit: usize) -> Self {
        Self {
            inbound,
            used: AtomicUsize::new(inbound),
            limit,
        }
    }

    #[cfg(test)]
    fn unlimited() -> Self {
        Self::new(0, 0)
    }

    /// Refuses a body of `more` bytes the request cannot hold.
    fn check(&self, more: u64) -> Result<(), Failure> {
        let total = self.used.load(Ordering::Relaxed) as u64 + more;
        if self.limit > 0 && total > self.limit as u64 {
            return Err(self.over(total));
        }
        Ok(())
    }

    fn claim(&self, n: usize) -> Result<(), Failure> {
        let used = self.used.fetch_add(n, Ordering::Relaxed) + n;
        if self.limit > 0 && used > self.limit {
            return Err(self.over(used as u64));
        }
        Ok(())
    }

    fn over(&self, total: u64) -> Failure {
        Failure::OverRequestLimit {
            downloaded: total.saturating_sub(self.inbound as u64),
        }
    }

    fn release(&self, n: usize) {
        self.used.fetch_sub(n, Ordering::Relaxed);
    }
}

fn settings() -> &'static MediaFetchSettings {
    SETTINGS.get_or_init(|| {
        MediaFetchSettings::new(&Default::default(), crate::ssrf::settings().clone())
    })
}

/// What the bridge's wire carries the bytes as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Base64,
    Bytes,
}

#[derive(Debug, Clone)]
pub enum FetchedData {
    Base64(String),
    Bytes(Vec<u8>),
}

impl FetchedData {
    pub fn into_base64(self) -> String {
        match self {
            Self::Base64(s) => s,
            Self::Bytes(b) => base64::engine::general_purpose::STANDARD.encode(b),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        match self {
            Self::Bytes(b) => b,
            // Our own encoding, so it always decodes.
            Self::Base64(s) => base64::engine::general_purpose::STANDARD
                .decode(s)
                .unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Fetched {
    pub mime_type: String,
    pub data: FetchedData,
}

/// The downloads of one request, keyed by URL. A URL the request repeats
/// is downloaded once; [`take`](Self::take) hands its last use the buffer
/// itself, so a URL used once is never copied.
#[derive(Debug, Default)]
pub struct FetchedMedia {
    slots: Mutex<HashMap<String, (Fetched, usize)>>,
    /// Time the downloads took, `None` when nothing was downloaded.
    spent: Option<Duration>,
}

impl FetchedMedia {
    /// `ctx` with the time the downloads took charged to its end-to-end
    /// budget, so the downloads and the upstream call share it. A
    /// streaming context's chunk-gap budget is not an end-to-end one and
    /// stays as it is.
    pub fn charge<'a>(&self, ctx: &'a BridgeContext) -> Cow<'a, BridgeContext> {
        let Some(spent) = self.spent else {
            return Cow::Borrowed(ctx);
        };
        let mut charged = ctx.clone();
        let left = |budget: Duration| budget.saturating_sub(spent).max(Duration::from_millis(1));
        if ctx.non_streaming_deadline.is_some() {
            charged.non_streaming_deadline = ctx.non_streaming_deadline.map(left);
        } else {
            charged.deadline = ctx.deadline.map(left);
        }
        Cow::Owned(charged)
    }

    pub fn take(&self, uri: &str) -> Option<Fetched> {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        let (media, uses) = slots.get_mut(uri)?;
        if *uses > 1 {
            *uses -= 1;
            return Some(media.clone());
        }
        slots.remove(uri).map(|(media, _)| media)
    }
}

/// One URL to download, with the first part that names it.
struct Wanted {
    uri: String,
    explicit_mime_type: Option<String>,
    location: String,
    uses: usize,
}

/// A media URL a request names, for a wire the chat form does not carry
/// (an Anthropic Messages body forwarded as it is).
pub struct MediaUrl {
    pub uri: String,
    /// The media type the request states for it, if any.
    pub mime_type: Option<String>,
    /// Where the request names it (`messages[2].content[0].content[1]`),
    /// prefixed to the error a failed download returns.
    pub location: String,
}

/// Download every `http(s)` media URL in the request's user turns that
/// `needs_fetch` says the upstream cannot read, as `encoding`. The
/// translation then takes each from the result instead of the URL.
///
/// Off (`upstream.media_fetch.enabled: false`), nothing is downloaded and
/// the translation refuses those parts. A failed download is a 400 naming
/// the part. All downloads share the request's own end-to-end upstream
/// budget; [`FetchedMedia::charge`] takes what they spent off the upstream
/// call's.
pub async fn fetch_media_urls(
    req: &ChatFormat,
    ctx: &BridgeContext,
    encoding: Encoding,
    needs_fetch: impl Fn(&Media<'_>) -> bool,
) -> Result<FetchedMedia, BridgeError> {
    fetch_media_urls_in(req, ctx, encoding, needs_fetch, false).await
}

/// [`fetch_media_urls`] for an upstream that also takes media inside a
/// tool result (`role:"tool"` content parts).
pub async fn fetch_media_urls_including_tool_results(
    req: &ChatFormat,
    ctx: &BridgeContext,
    encoding: Encoding,
    needs_fetch: impl Fn(&Media<'_>) -> bool,
) -> Result<FetchedMedia, BridgeError> {
    fetch_media_urls_in(req, ctx, encoding, needs_fetch, true).await
}

async fn fetch_media_urls_in(
    req: &ChatFormat,
    ctx: &BridgeContext,
    encoding: Encoding,
    needs_fetch: impl Fn(&Media<'_>) -> bool,
    tool_results: bool,
) -> Result<FetchedMedia, BridgeError> {
    if !settings().enabled {
        return Ok(FetchedMedia::default());
    }
    let mut urls: Vec<MediaUrl> = Vec::new();
    // Every part naming a URL takes the download from the result, whether
    // or not that part alone would have needed it, so all are counted.
    let mut occurrences: HashMap<&str, usize> = HashMap::new();
    // System turns are included: the Anthropic translation carries a
    // system turn that follows the conversation as a user turn.
    for (message, m) in req.messages.iter().enumerate() {
        let scanned = matches!(m.role, Role::User | Role::System | Role::Developer)
            || (tool_results && m.role == Role::Tool);
        if !scanned {
            continue;
        }
        for (part, block) in m.content_blocks.iter().flatten().enumerate() {
            let Ok(ContentPart::Media(media)) = parse_part(block) else {
                continue;
            };
            let MediaSource::Uri {
                uri,
                mime_type,
                explicit,
            } = &media.source
            else {
                continue;
            };
            *occurrences.entry(uri).or_default() += 1;
            if !matches!(media.source.scheme().as_deref(), Some("http" | "https"))
                || !needs_fetch(&media)
            {
                continue;
            }
            urls.push(MediaUrl {
                uri: uri.to_string(),
                mime_type: mime_type.clone().filter(|_| *explicit),
                location: format!("messages[{message}].content[{part}]"),
            });
        }
    }
    let uses = |uri: &str| occurrences.get(uri).copied().unwrap_or(1);
    fetch_wanted(dedupe(urls, uses), ctx, encoding).await
}

/// Download `urls` as `encoding` — the [`fetch_media_urls`] rules for a
/// request whose media the caller has already located. Each URL is
/// downloaded once however often it is named, and every naming takes it
/// from the result.
pub async fn fetch_urls(
    urls: Vec<MediaUrl>,
    ctx: &BridgeContext,
    encoding: Encoding,
) -> Result<FetchedMedia, BridgeError> {
    if !settings().enabled {
        return Ok(FetchedMedia::default());
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    for u in &urls {
        *counts.entry(u.uri.clone()).or_default() += 1;
    }
    let urls: Vec<MediaUrl> = urls
        .into_iter()
        .filter(|u| Url::parse(&u.uri).is_ok_and(|p| matches!(p.scheme(), "http" | "https")))
        .collect();
    let uses = |uri: &str| counts.get(uri).copied().unwrap_or(1);
    fetch_wanted(dedupe(urls, uses), ctx, encoding).await
}

/// Whether `upstream.media_fetch` is on, i.e. whether a URL the upstream
/// cannot read is downloaded rather than refused.
pub fn enabled() -> bool {
    settings().enabled
}

fn dedupe(urls: Vec<MediaUrl>, uses: impl Fn(&str) -> usize) -> Vec<Wanted> {
    let mut wanted: Vec<Wanted> = Vec::new();
    let mut seen: HashMap<String, ()> = HashMap::new();
