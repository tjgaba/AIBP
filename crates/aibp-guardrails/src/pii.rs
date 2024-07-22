//! In-process sensitive-data detection + redaction guardrail (#932).
//!
//! Two detector sources mix in one rule list:
//! - built-in detectors (`BUILTIN_DETECTORS`): curated regexes for common
//!   PII/secret shapes, several backed by a checksum validator (Luhn for
//!   bank cards, ISO 7064 MOD 11-2 for Chinese national IDs) so a random
//!   digit run doesn't false-positive;
//! - custom patterns: operator-supplied regexes.
//!
//! Each rule carries an action:
//! - `Block`: the request/response is rejected (422 content-filter) —
//!   same enforcement path as the keyword blocklist.
//! - `Mask`: each matched span is rewritten to the rule's replacement
//!   text (`[<DETECTOR>_REDACTED]` by default, or an operator-configured
//!   `replacement`) and processing continues. Callers apply the rewrite
//!   through [`crate::Guardrail::redact_input_text`] /
//!   [`crate::Guardrail::redact_output_text`].
//!
//! Capture-group scoping (AIBP-Cloud#1334): a rule whose regex declares
//! at least one capture group replaces (and checksum-validates) ONLY
//! group 1 of each match; the rest of the match is kept verbatim. This is
//! how a rule expresses "replace the value, keep the key" for shapes like
//! `"version": "12.1"` — the `regex` crate has no lookaround, so context
//! can only be consumed by the match and preserved via the group split.
//! A regex without capture groups keeps the original whole-match
//! semantics.
//!
//! The detector NAME is the only thing that ever leaves this module —
//! block reasons, telemetry counts, and mask tokens all carry the name,
//! never the matched value (#153 anti-leak rule, and the #932 acceptance
//! criterion that redacted values must not appear in gateway logs). An
//! operator-configured `replacement` is config, not matched content, so
//! it may appear in rewritten payloads by design.

use std::borrow::Cow;
use std::collections::BTreeMap;

use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use regex::Regex;

use aibp_core::models::GuardrailMonitorHit;

use crate::{Guardrail, GuardrailVerdict, Redaction, ScanSegment, SegmentRole, StreamOutputPolicy};

/// What to do when a detector matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiiAction {
    /// Rewrite the matched span to the rule's replacement text
    /// (`[<DETECTOR>_REDACTED]` by default) and continue.
    Mask,
    /// Reject the request/response (422 content-filter).
    Block,
}

impl PiiAction {
    /// Parse the wire string. `None` for anything unrecognised — the
    /// build layer decides whether to fall back or reject.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "mask" => Some(PiiAction::Mask),
            "block" => Some(PiiAction::Block),
            _ => None,
        }
    }
}

/// Secondary validator applied to each regex match before it counts as a
/// detection. Cuts false positives on digit-run detectors where the regex
/// alone is too permissive.
type MatchValidator = fn(&str) -> bool;

/// One compiled detector rule.
pub struct PiiRule {
    /// Detector id (built-in) or operator-assigned custom-pattern name.
    /// Surfaced in mask tokens / reasons / counts.
    name: String,
    regex: Regex,
    action: PiiAction,
    validate: Option<MatchValidator>,
    /// The literal text a masked span is rewritten to: the pre-computed
    /// `[<NAME>_REDACTED]` token, or the operator-configured
    /// `replacement` override (see [`PiiRule::with_replacement`]).
    mask_token: String,
    /// `true` when the regex declares at least one capture group — the
    /// rule then replaces and validates ONLY group 1 of each match,
    /// keeping the rest of the match verbatim (module docs).
    group_scoped: bool,
}

impl PiiRule {
    pub fn new(
        name: impl Into<String>,
        pattern: &str,
        action: PiiAction,
        validate: Option<MatchValidator>,
    ) -> Result<Self, regex::Error> {
        let name = name.into();
        let mask_token = mask_token(&name);
        let regex = Regex::new(pattern)?;
        // captures_len() counts group 0 (the whole match), so > 1 means
        // the pattern declares explicit groups. `(?:…)` doesn't count.
        let group_scoped = regex.captures_len() > 1;
        Ok(Self {
            regex,
            name,
            action,
            validate,
            mask_token,
            group_scoped,
        })
    }

    /// Override the default `[<NAME>_REDACTED]` mask token with an
    /// operator-configured literal replacement (AIBP-Cloud#1334).
    /// `None` keeps the default; an empty string deletes the span.
    /// The text is used verbatim — no `$n` group expansion.
    pub fn with_replacement(mut self, replacement: Option<String>) -> Self {
        if let Some(r) = replacement {
            self.mask_token = r;
        }
        self
    }

    /// `true` when `candidate` is a real detection (regex already matched;
    /// this applies the optional checksum validator).
    fn accepts(&self, candidate: &str) -> bool {
        self.validate.is_none_or(|v| v(candidate))
    }

    /// The span of `caps` this rule replaces and validates: group 1 for a
    /// group-scoped rule, the whole match otherwise. `None` when group 1
    /// did not participate in this match (an alternation branch without
    /// it) — the match is then not a detection and stays untouched.
    fn target_span<'t>(&self, caps: &regex::Captures<'t>) -> Option<regex::Match<'t>> {
        caps.get(if self.group_scoped { 1 } else { 0 })
    }

    /// First validated match in `text`, or `None`.
    fn detects(&self, text: &str) -> bool {
        if self.group_scoped {
            // Group-scoped rules validate group 1, so the (slower)
            // captures iterator is required; the built-in detectors have
            // no groups and stay on the find_iter fast path below.
            self.regex.captures_iter(text).any(|caps| {
                self.target_span(&caps)
                    .is_some_and(|g| self.accepts(g.as_str()))
            })
        } else {
            self.regex.find_iter(text).any(|m| self.accepts(m.as_str()))
        }
    }

    /// Rewrite every validated match in `text` to the rule's mask token —
    /// only group 1 of the match for a group-scoped rule. Returns the
    /// match count (0 = `text` returned unchanged).
    fn mask_all<'t>(&self, text: &'t str) -> (Cow<'t, str>, u32) {
        let mut count = 0u32;
        let out = self.regex.replace_all(text, |caps: &regex::Captures<'_>| {
            let whole = caps.get(0).expect("group 0 always participates");
            match self.target_span(caps) {
                Some(target) if self.accepts(target.as_str()) => {
                    count += 1;
                    if self.group_scoped {
                        // Keep the match's bytes outside group 1 verbatim.
                        let m = whole.as_str();
                        let mut out =
                            String::with_capacity(m.len() - target.len() + self.mask_token.len());
                        out.push_str(&m[..target.start() - whole.start()]);
                        out.push_str(&self.mask_token);
                        out.push_str(&m[target.end() - whole.start()..]);
                        out
                    } else {
                        self.mask_token.clone()
                    }
                }
                _ => whole.as_str().to_string(),
            }
        });
        (out, count)
    }
}

/// `[<NAME>_REDACTED]`, uppercased, non-alphanumerics folded to `_` so an
/// operator-assigned custom name can't inject brackets/spaces into the token.
fn mask_token(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    format!("[{cleaned}_REDACTED]")
}

/// One built-in detector: `(id, pattern, validator)`.
///
/// Patterns lean conservative — `\b` boundaries and checksum validators —
/// because a mask false-positive corrupts user content (worse than a
/// keyword-blocklist false positive, which merely rejects). IDs are wire
/// contract: cp-api's validator and the dashboard's detector list carry
/// the same set.
pub const BUILTIN_DETECTORS: &[(&str, &str, Option<MatchValidator>)] = &[
    (
        "email",
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        None,
    ),
    // Chinese mainland mobile: 1[3-9] + 9 digits, standalone digit run.
    ("china_mobile", r"\b1[3-9]\d{9}\b", None),
    // 18-char Chinese national ID (17 digits + check char), verified with
    // the ISO 7064 MOD 11-2 checksum.
    (
        "china_id_card",
        r"\b\d{17}[0-9Xx]\b",
        Some(china_id_checksum),
    ),
    // 13–19 digit PAN (bank/credit card), Luhn-verified.
    ("bank_card", r"\b\d{13,19}\b", Some(luhn_checksum)),
    ("us_ssn", r"\b\d{3}-\d{2}-\d{4}\b", None),
    (
        "ip_address",
        r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b",
        None,
    ),
    // Well-known credential signatures: OpenAI, AWS access key id, GitHub
    // (classic + fine-grained), Slack, Google API key.
    (
        "api_key",
        r"\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})\b",
        None,
    ),
    (
        "jwt",
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
        None,
    ),
    (
        "private_key",
        r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        None,
    ),
];

/// Look up a built-in detector by id and compile it with `action`.
pub fn builtin_rule(id: &str, action: PiiAction) -> Option<PiiRule> {
    BUILTIN_DETECTORS
        .iter()
        .find(|(name, _, _)| *name == id)
        .map(|(name, pattern, validate)| {
            PiiRule::new(*name, pattern, action, *validate)
                .expect("built-in PII detector pattern must compile")
        })
}

/// ISO 7064 MOD 11-2 check for the 18-char Chinese national ID.
fn china_id_checksum(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 18 {
        return false;
    }
    const WEIGHTS: [u32; 17] = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2];
    const CHECK: [u8; 11] = *b"10X98765432";
    let mut sum = 0u32;
    for (i, b) in bytes[..17].iter().enumerate() {
        if !b.is_ascii_digit() {
            return false;
        }
        sum += u32::from(b - b'0') * WEIGHTS[i];
    }
    let expected = CHECK[(sum % 11) as usize];
    bytes[17].to_ascii_uppercase() == expected
}

/// Luhn check for payment-card numbers.
fn luhn_checksum(s: &str) -> bool {
    let mut sum = 0u32;
    let mut double = false;
    for b in s.bytes().rev() {
        if !b.is_ascii_digit() {
            return false;
        }
        let mut d = u32::from(b - b'0');
        if double {
