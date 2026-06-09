//! Single-`*` wildcard matching, shared by API-key model allowlists
//! ([`crate::models::ApiKey::can_access`]) and the proxy's wildcard model
//! resolution (`provider/*` aliases).
//!
//! Only one `*` per pattern is supported — enough for the common
//! `provider/*` / `prefix-*-suffix` shapes and avoids pulling a regex engine
//! into the hot path. The literals on either side of the `*` anchor the
//! candidate at both ends, so a pattern matches the *whole* name.

/// Match `candidate` against a `*`-glob `pattern` that contains **exactly one**
/// `*`, returning the substring bound to the `*` on success.
///
/// `openai/*` matches `openai/gpt-4o` (capture `gpt-4o`) but not
/// `azure/openai/x` (the prefix must anchor the start). A pattern with no `*`,
/// or with more than one `*`, is unsupported and returns `None` — callers treat
/// those as plain literals.
pub fn wildcard_capture(pattern: &str, candidate: &str) -> Option<String> {
    let star = pattern.find('*')?;
    if pattern[star + 1..].contains('*') {
        return None; // only a single '*' is supported
    }
    let prefix = &pattern[..star];
    let suffix = &pattern[star + 1..];
    if candidate.len() < prefix.len() + suffix.len() {
        return None; // prefix and suffix would overlap
    }
    if candidate.starts_with(prefix) && candidate.ends_with(suffix) {
        Some(candidate[prefix.len()..candidate.len() - suffix.len()].to_string())
    } else {
        None
    }
}

/// Whether `pattern` matches `candidate`. A pattern with a single `*` is
/// glob-matched; any other pattern matches only an exactly-equal candidate.
///
/// Same decision as `wildcard_capture(..).is_some()` but without
/// materialising the capture — this runs on the per-request authz path,
/// where a bare `"*"` allowlist entry would otherwise copy the whole
/// candidate just to discard it.
pub fn wildcard_matches(pattern: &str, candidate: &str) -> bool {
    let Some(star) = pattern.find('*') else {
        return pattern == candidate;
    };
    if pattern[star + 1..].contains('*') {
        return false; // only a single '*' is supported
    }
    let prefix = &pattern[..star];
    let suffix = &pattern[star + 1..];
    candidate.len() >= prefix.len() + suffix.len()
        && candidate.starts_with(prefix)
        && candidate.ends_with(suffix)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_star_captures_the_rest() {
        assert_eq!(
            wildcard_capture("openai/*", "openai/gpt-4o").as_deref(),
            Some("gpt-4o")
        );
        assert_eq!(
            wildcard_capture("openai/*", "openai/gpt-4o-mini").as_deref(),
            Some("gpt-4o-mini")
        );
