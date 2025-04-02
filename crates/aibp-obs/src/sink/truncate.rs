//! Structure-preserving truncation for captured prompt/response content.
//!
//! Captured content is frequently serialized JSON (the chat prompt is the
//! serialized request; image/embedding responses are serialized JSON too).
//! A blunt byte cut at `content_max_bytes` breaks the JSON mid-value, so a
//! log console can no longer render the field hierarchy of a large payload
//! (AIBP-Cloud#1014). When oversized content parses as JSON it is instead
//! reduced *structurally*, so the logged field stays valid JSON:
//!
//! - long string values keep a prefix plus an inline
//!   `...[aibp: truncated, N bytes total]` marker inside the string;
//! - base64 data URIs collapse to a compact placeholder;
//! - long arrays keep head+tail samples around an
//!   `{"_aibp_truncated": true, "omitted_items": N}` placeholder element;
//! - objects keep every key so the shape stays navigable.
//!
//! Reduction walks [`LADDER`] until the serialized result fits the cap.
//! Non-JSON content — and pathological JSON that cannot fit even at the
//! tightest rung — falls back to the historical UTF-8-safe byte cut, so
//! the byte cap is always honored. Re-serialization orders object keys
//! alphabetically (serde_json map ordering); accepted for over-cap
//! payloads in exchange for keeping the structure intact.

use std::borrow::Cow;

use serde_json::Value;

/// Reduction rungs, tried in order: (per-string byte cap, array head keep,
/// array tail keep). Ends tight enough that anything structurally
/// reducible fits well below the smallest real-world cap.
const LADDER: &[(usize, usize, usize)] = &[
    (8192, 64, 16),
    (2048, 24, 8),
    (512, 10, 4),
    (128, 5, 2),
    (32, 2, 1),
];

/// Truncate `s` to at most `max_bytes`. Oversized valid JSON is reduced
/// structurally (stays valid JSON); anything else falls back to a
/// UTF-8-boundary byte cut. Returns the content and whether it was cut.
///
/// Worst-case cost (only when the content exceeds the cap AND a
/// full-content exporter is enabled): one parse, one stats pass, and up
/// to |LADDER| build+serialize rounds over the tree. Structurally
/// irreducible payloads (no long strings, no long arrays) skip every
/// rung and pay parse + one compact serialize before the byte-cut
/// fallback.
pub(crate) fn truncate_content(s: &str, max_bytes: usize) -> (Cow<'_, str>, bool) {
    if s.len() <= max_bytes {
        return (Cow::Borrowed(s), false);
    }
    if let Ok(root) = serde_json::from_str::<Value>(s) {
        // Whitespace-heavy (pretty-printed) input may already fit once
        // compacted, with nothing dropped; this is also the baseline the
        // rung skip below compares against.
        if let Ok(compact) = serde_json::to_string(&root) {
            if compact.len() <= max_bytes {
                return (Cow::Owned(compact), true);
            }
        }
        let (mut max_str, mut max_arr) = (0usize, 0usize);
        measure(&root, &mut max_str, &mut max_arr);
        for &(string_cap, head, tail) in LADDER {
            // A rung that caps no string and samples no array reproduces
            // the compact serialization — already known not to fit.
            if string_cap >= max_str && head + tail + 1 >= max_arr {
                continue;
            }
            let reduced = shrink(&root, string_cap, head, tail);
            if let Ok(out) = serde_json::to_string(&reduced) {
                if out.len() <= max_bytes {
                    return (Cow::Owned(out), true);
                }
            }
        }
    }
    let (cut, _) = truncate_on_char_boundary(s, max_bytes);
    (Cow::Borrowed(cut), true)
}

/// One pass over the tree: the largest string (bytes) and largest array
/// (element count) anywhere — used to skip ladder rungs that cannot
/// change anything.
fn measure(v: &Value, max_str: &mut usize, max_arr: &mut usize) {
    match v {
        Value::String(s) => *max_str = (*max_str).max(s.len()),
        Value::Array(items) => {
            *max_arr = (*max_arr).max(items.len());
            for i in items {
                measure(i, max_str, max_arr);
            }
        }
        Value::Object(map) => {
            for val in map.values() {
                measure(val, max_str, max_arr);
            }
        }
        _ => {}
    }
}

/// Truncate `s` to at most `max_bytes`, backing up to the previous UTF-8 char
/// boundary so the slice stays valid. Returns the slice and whether it was cut.
pub(crate) fn truncate_on_char_boundary(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s[..end], true)
}

/// Build a reduced copy of `v`: strings capped at `string_cap` bytes,
