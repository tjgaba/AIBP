//! Byte-splicing rewrite of JSON string VALUES (AIBP-Cloud#1330).
//!
//! The MCP write-back channel must return every byte outside a masked
//! span verbatim. A `serde_json::Value` round-trip cannot promise that:
//! this workspace's `Map` is a BTreeMap (keys re-sort), and numbers
//! re-serialise canonically (`1e3` → `1000.0`). So this module never
//! re-serialises the document — it scans the raw bytes once, decodes
//! only the string values a path predicate selects, and splices the
//! re-encoded replacements back into the original buffer. Everything
//! else — key order, whitespace, number spellings, escape choices —
//! survives byte-for-byte.
//!
//! Object KEYS are never offered for rewrite (they are schema, not
//! data — same rule as `collect_string_leaves` in the MCP scan path),
//! but they ARE decoded to build the path handed to the predicate.
//!
//! The scanner is iterative, so deeply nested JSON does not consume the
//! Rust call stack. [`MAX_JSON_DEPTH`] bounds its per-request traversal
//! allocations. It still fails safe: any unexpected byte, overrun, or
//! depth excess returns an error rather than a partially rewritten document.
//! Callers decide the failure policy (the MCP output hook fails closed).

use std::ops::Range;

/// One step of the path from the document root to a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathSeg {
    /// Object member, key decoded (escapes resolved).
    Key(String),
    /// Array element index.
    Index(usize),
}

impl PathSeg {
    /// `true` when this segment is `Key(name)`.
    pub fn is_key(&self, name: &str) -> bool {
        matches!(self, PathSeg::Key(k) if k == name)
    }
}

/// Scanner failure. Carries no document content (the byte offset only),
/// so an error can be logged without leaking the payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpliceErrorKind {
    Invalid,
    DepthExceeded,
    Unevaluable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("json splice scan failed at byte {at}")]
pub struct SpliceError {
    at: usize,
    kind: SpliceErrorKind,
}

impl SpliceError {
    /// Whether the scanner stopped at its bounded traversal limit rather than
    /// because the input was malformed.
    pub(crate) fn is_depth_exceeded(self) -> bool {
        self.kind == SpliceErrorKind::DepthExceeded
    }

    /// Whether source selection could not safely establish the fields a
    /// guardrail is allowed to inspect. Unlike an invalid raw JSON document,
    /// this must not fall back to scanning the whole body: that could expose
    /// an opaque media carrier to an external guardrail.
    pub(crate) fn is_unevaluable(self) -> bool {
        matches!(
            self.kind,
            SpliceErrorKind::DepthExceeded | SpliceErrorKind::Unevaluable
        )
    }

    /// Report an exhausted JSON traversal budget from a selector which uses
    /// the same bounded raw-JSON policy as this scanner. Selectors retain raw
    /// fragments rather than source offsets, so the synthetic error uses the
    /// start of that fragment as its safe, non-payload-bearing location.
    pub(crate) fn depth_exceeded() -> Self {
        Self {
            at: 0,
            kind: SpliceErrorKind::DepthExceeded,
        }
    }

    /// Report a typed carrier that cannot be safely selected without falling
    /// back to raw source text.
    pub(crate) fn unevaluable() -> Self {
        Self {
            at: 0,
            kind: SpliceErrorKind::Unevaluable,
        }
    }
}

/// Traversal depth cap. This keeps the iterative scanner stack-safe without
/// allowing an unbounded JSON path/frame allocation from an unbounded raw
/// passthrough body. It remains well beyond serde_json's usual recursion cap.
pub(crate) const MAX_JSON_DEPTH: usize = 4_096;

/// Bounded collection policy for decoded JSON text passed to guardrails.
/// Source selectors use the same limits so a wide document cannot shift its
/// allocation from selector bookkeeping into decoded scan text.
pub(crate) const MAX_JSON_SCAN_VALUES: usize = 1_024;
pub(crate) const MAX_JSON_SCAN_TEXT_BYTES: usize = 256 * 1024;

/// Validate JSON-number syntax without materializing the value. serde_json
/// can reject a syntactically valid number outside its runtime numeric range.
pub(crate) fn is_json_number(token: &[u8]) -> bool {
    let mut pos = 0;
    if token.get(pos) == Some(&b'-') {
        pos += 1;
    }
    match token.get(pos) {
        Some(b'0') => pos += 1,
        Some(b'1'..=b'9') => {
            pos += 1;
            while token.get(pos).is_some_and(|byte| byte.is_ascii_digit()) {
                pos += 1;
            }
        }
        _ => return false,
    }
    if token.get(pos) == Some(&b'.') {
        pos += 1;
        let fraction_start = pos;
        while token.get(pos).is_some_and(|byte| byte.is_ascii_digit()) {
            pos += 1;
        }
        if pos == fraction_start {
            return false;
        }
    }
    if matches!(token.get(pos), Some(b'e' | b'E')) {
        pos += 1;
        if matches!(token.get(pos), Some(b'+' | b'-')) {
            pos += 1;
        }
        let exponent_start = pos;
        while token.get(pos).is_some_and(|byte| byte.is_ascii_digit()) {
            pos += 1;
        }
        if pos == exponent_start {
            return false;
        }
    }
    pos == token.len()
}

/// Rewrite the string values of `input` selected by `should_rewrite`,
/// leaving every other byte untouched.
///
/// For each string VALUE (never a key) whose path satisfies the
/// predicate, the decoded text is offered to `rewrite`; `Some(new)`
/// replaces that value's bytes with the JSON encoding of `new`.
///
/// Returns `Ok(None)` when nothing changed (callers keep the original
/// buffer — the no-hit case allocates nothing), `Ok(Some(bytes))` with
/// the spliced document otherwise.
pub fn rewrite_string_values(
    input: &[u8],
    mut should_rewrite: impl FnMut(&[PathSeg]) -> bool,
    mut rewrite: impl FnMut(&str) -> Option<String>,
) -> Result<Option<Vec<u8>>, SpliceError> {
    enum Frame {
        Object,
        Array,
    }

    let err = |at: usize| SpliceError {
        at,
        kind: SpliceErrorKind::Invalid,
    };
    std::str::from_utf8(input).map_err(|error| err(error.valid_up_to()))?;
    let mut splices: Vec<(Range<usize>, String)> = Vec::new();
    let mut path: Vec<PathSeg> = Vec::new();
    let mut frames: Vec<Frame> = Vec::new();
    let mut pos = 0usize;

    let skip_ws = |pos: &mut usize| {
        while *pos < input.len() && matches!(input[*pos], b' ' | b'\t' | b'\n' | b'\r') {
            *pos += 1;
        }
    };
    // Span of the string token starting at `start` (must be `"`),
    // inclusive of both quotes.
    let scan_string = |start: usize| -> Result<usize, SpliceError> {
        let mut i = start + 1;
        while i < input.len() {
            match input[i] {
                b'\\' => match input.get(i + 1).copied() {
                    Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => i += 2,
                    Some(b'u') => {
                        let Some(hex) = input.get(i + 2..i + 6) else {
                            return Err(err(i));
                        };
                        if !hex.iter().all(|byte| byte.is_ascii_hexdigit()) {
                            return Err(err(i));
                        }
                        i += 6;
                    }
                    _ => return Err(err(i)),
                },
                b'"' => return Ok(i + 1),
                0..=0x1f => return Err(err(i)),
                _ => i += 1,
            }
        }
        Err(err(start))
    };
    let decode_str = |range: Range<usize>| -> Result<String, SpliceError> {
        let at = range.start;
        serde_json::from_slice::<String>(&input[range]).map_err(|_| SpliceError {
            at,
            kind: SpliceErrorKind::Invalid,
        })
    };

    // `true` → the loop continues at a VALUE position; `false` → the
    // value just ended and the closer/comma logic below runs.
    'value: loop {
