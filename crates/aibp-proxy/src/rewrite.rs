//! Entry-level URL rewriting (`proxy.url_rewrites`).
//!
//! Applied to every proxy-listener request **before** route matching (the
//! admin and metrics listeners never see this layer): the first rule whose
//! host condition and `match` regex match rewrites it — once, no cascading —
//! and the request then flows through the normal endpoint (auth, ACL, quota,
//! metrics labelling) as if the client had sent the rewritten path. A miss
//! leaves the request untouched.
//!
//! Replacement substitutes the **matched portion** of the path, with
//! `$1`/`${name}` expanding capture groups; the query string is preserved as
//! sent. Patterns are matched against the **raw, percent-encoded** request
//! path — no decoding, no normalization — unlike gateways that match a
//! decoded `$uri`. Rules were validated at config load (`Config::validate`:
//! regex syntax, template group references, forbidden template characters),
//! so compiling them here cannot fail on operator input.

use std::borrow::Cow;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http;
use axum::middleware::Next;
use axum::response::Response;
use regex::Regex;

use aibp_core::UrlRewriteRule;

use crate::state::ProxyState;

/// One boot-compiled rewrite rule.
pub struct CompiledRewrite {
    name: Option<String>,
    hosts: Option<Vec<String>>,
    pattern: Regex,
    replacement: String,
}

impl CompiledRewrite {
    /// The rewritten path, or `None` when the rule does not match.
    fn apply(&self, path: &str) -> Option<String> {
        match self.pattern.replace(path, self.replacement.as_str()) {
            // `replace` hands the haystack back untouched on a miss.
            Cow::Borrowed(_) => None,
            Cow::Owned(rewritten) => Some(rewritten),
        }
    }

    fn label(&self) -> &str {
        self.name.as_deref().unwrap_or("<unnamed>")
    }
}

/// Compile the configured rules in declaration order.
///
/// Invariant: every pattern was syntax-checked by `Config::validate` at
/// load, so a panic here means a caller constructed a `ProxyConfig` with an
/// unvalidated pattern.
pub fn compile(rules: &[UrlRewriteRule]) -> Arc<[CompiledRewrite]> {
    rules
        .iter()
        .map(|rule| CompiledRewrite {
            name: rule.name.clone(),
            hosts: rule.hosts.clone(),
            pattern: Regex::new(&rule.pattern)
                .expect("proxy.url_rewrites pattern is validated at config load"),
            replacement: rule.replacement.clone(),
        })
        .collect()
}

/// Middleware: apply the first matching rewrite rule to the request path.
pub async fn rewrite_request_uri(
    State(state): State<ProxyState>,
    mut request: Request,
    next: Next,
) -> Response {
    let host = crate::host::inbound_host(&request);
    let fired = state.url_rewrites.iter().find_map(|rule| {
        if let Some(hosts) = &rule.hosts {
            if !host
                .as_deref()
                .is_some_and(|host| aibp_core::host::matches(hosts, host))
            {
                return None;
            }
        }
        let path = request.uri().path();
        rule.apply(path).map(|to| (rule, path.to_owned(), to))
    });
    if let Some((rule, from, to)) = fired {
        match with_path(request.uri(), &to) {
            Ok(uri) => {
                tracing::debug!(rule = rule.label(), %from, %to, "url rewrite applied");
