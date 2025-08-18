//! Keyword + regex blocklist guardrail.
//!
//! Two pattern flavours mix freely in the same blocklist:
//! - `Literal(s)`: case-insensitive substring match.
//! - `Regex(re)`: compiled once at construction; case-sensitivity is
//!   the caller's responsibility (use `(?i)` in the regex if needed).
//!
//! Applies to both input messages (concatenated content of every
//! message) and output content. Whichever side a request triggers, the
//! verdict carries the matching pattern text in `reason` so operators
//! can debug from the access log.

use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use regex::Regex;

use aibp_core::models::GuardrailMonitorHit;

use crate::{Guardrail, GuardrailVerdict, ScanSegment};

#[derive(Debug, Clone)]
pub enum KeywordRule {
    Literal(String),
    Regex(Regex),
}

impl KeywordRule {
    pub fn literal(s: impl Into<String>) -> Self {
        Self::Literal(s.into())
    }

    pub fn regex(pattern: &str) -> Result<Self, regex::Error> {
        Regex::new(pattern).map(Self::Regex)
    }

    fn matches(&self, haystack: &str) -> bool {
        match self {
            KeywordRule::Literal(needle) => {
                let h = haystack.to_lowercase();
                let n = needle.to_lowercase();
                !needle.is_empty() && h.contains(&n)
            }
            KeywordRule::Regex(re) => re.is_match(haystack),
        }
    }

    fn description(&self) -> String {
        match self {
            KeywordRule::Literal(s) => format!("literal {s:?}"),
            KeywordRule::Regex(r) => format!("regex /{}/", r.as_str()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct KeywordBlocklist {
    rules: Vec<KeywordRule>,
    /// Apply on input messages.
    pub check_input_enabled: bool,
    /// Apply on output content.
    pub check_output_enabled: bool,
    /// The row's `fail_open`, governing BOTH hooks — see
    /// `fails_closed_on_output`. A local rule never calls out, so it has
    /// no provider outage to survive; but it still cannot evaluate a body
    /// the gateway could not decode, and this says what the operator
    /// wants done about that. Defaults to the row default (fail-closed);
    /// `with_fail_open` is how the snapshot build sets it.
    fail_open: bool,
}

impl KeywordBlocklist {
    pub fn new(rules: Vec<KeywordRule>) -> Self {
        Self {
            rules,
            check_input_enabled: true,
            check_output_enabled: true,
            fail_open: false,
        }
    }

    /// Apply the row's `fail_open` policy. This kind has no per-hook
    /// split, so the one value governs both.
    pub fn with_fail_open(mut self, fail_open: bool) -> Self {
        self.fail_open = fail_open;
        self
    }

    pub fn input_only(rules: Vec<KeywordRule>) -> Self {
        Self {
            rules,
            check_input_enabled: true,
            check_output_enabled: false,
            fail_open: false,
        }
    }

    pub fn output_only(rules: Vec<KeywordRule>) -> Self {
        Self {
            rules,
            check_input_enabled: false,
            check_output_enabled: true,
            fail_open: false,
        }
    }

    fn first_match<'a>(&'a self, text: &str) -> Option<&'a KeywordRule> {
        self.rules.iter().find(|r| r.matches(text))
    }
}

#[async_trait]
impl Guardrail for KeywordBlocklist {
    fn name(&self) -> &'static str {
        "keyword_blocklist"
    }

    /// Only force streamed-output hold-back when this blocklist actually
    /// checks output (#466). An input-only keyword guard must not buffer.
    fn runs_on_output(&self) -> bool {
        self.check_output_enabled
