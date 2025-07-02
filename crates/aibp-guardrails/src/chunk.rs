//! The one place a provider's per-call size limit is turned into calls.
//!
//! Every remote guardrail kind talks to an API that caps how much text
//! one call may carry. The family-wide contract (AIBP-Cloud#1382) is:
//!
//! - **Content is never truncated to fit a limit.** Over-limit text is
//!   split and *every* piece is submitted. Truncating lets a caller hide
//!   content past the cap behind a clean verdict, which is a bypass the
//!   caller controls — and it is silent, because the call succeeds and
//!   the row reports a pass (AIBP-Cloud#1381, and #448 before it).
//! - **There is no cap on the number of pieces.** A request costs as
//!   many provider calls as its content needs. A cap would reintroduce
//!   unscanned content through the back door.
//! - **The split is lossless**, so a kind that writes masked text back
//!   can concatenate the per-chunk replacements and reproduce the
//!   caller's content exactly.
//!
//! Kinds whose provider imposes no documented limit (`bedrock`,
//! `lakera`, `presidio`, `openai_moderation`) submit whole and do not
//! use this module; their bound is the provider's own.

/// Split `text` into chunks of at most `max_chars` **characters**,
/// preferring to break after whitespace.
///
/// Lossless by construction: `chunks.concat() == text`, so callers that
/// mask can rebuild the original from per-chunk replacements. Character-
/// counted rather than byte-counted because the provider limits this
/// module serves are documented in characters — and byte slicing would
/// split a multi-byte character in half.
///
/// A whitespace-free run longer than `max_chars` is split mid-run rather
/// than truncated: the entire token must still be evaluated (#448).
/// Empty input yields no chunks, never `[""]`.
pub(crate) fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    debug_assert!(max_chars > 0, "max_chars must be positive");
    if text.is_empty() || max_chars == 0 {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.to_owned()];
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let hard_end = (start + max_chars).min(chars.len());
        // Break after the last whitespace in the window so the separator
        // stays with the chunk it followed — dropping it would make the
        // concatenation lossy. No whitespace in range means a long token:
        // split it at the hard limit rather than overshoot.
        let end = if hard_end == chars.len() {
            hard_end
        } else {
            chars[start..hard_end]
                .iter()
                .rposition(|c| c.is_whitespace())
                .map_or(hard_end, |i| start + i + 1)
        };
        chunks.push(chars[start..end].iter().collect());
        start = end;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
