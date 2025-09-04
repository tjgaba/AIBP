//! YAML tree → JSON document conversion with `${VAR}` interpolation.
//!
//! Interpolation runs on string scalars in the *parsed* YAML tree —
//! after the YAML parse, before the JSON conversion — so an environment
//! value can never inject YAML structure. Mapping keys are deliberately
//! not interpolated for the same reason.
//!
//! Interpolation grammar (normative for the resources file):
//! - `${VAR}`  → the value of environment variable `VAR`; partial
//!   interpolation is supported (`https://${HOST}/v1`). A missing or
//!   empty variable is an error.
//! - `$$`      → a literal `$`.
//! - bare `$VAR` (no braces) is NOT interpolated and passes through.

use serde_json::{Map, Number, Value};
use yaml_rust2::Yaml;

/// Environment lookup used by interpolation. Production passes
/// `std::env::var(..).ok()`; tests inject a closed map so they never
/// mutate process-global env state.
pub(crate) type EnvLookup<'a> = &'a dyn Fn(&str) -> Option<String>;

/// Interpolate `${VAR}` references in one string scalar.
pub(crate) fn interpolate_str(input: &str, env: EnvLookup<'_>) -> Result<String, String> {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '$' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            // `$$` → literal `$`.
            Some('$') => {
                chars.next();
                out.push('$');
            }
            // `${VAR}` → env lookup.
            Some('{') => {
                chars.next();
                let mut name = String::new();
                let mut closed = false;
                for c2 in chars.by_ref() {
                    if c2 == '}' {
                        closed = true;
                        break;
                    }
                    name.push(c2);
                }
                if !closed {
                    return Err(format!(
                        "unterminated `${{` in value {input:?} — close it with `}}` \
                         or escape the dollar sign as `$$`"
                    ));
                }
                if name.is_empty() {
                    return Err("empty variable name in `${}`".into());
                }
                match env(&name) {
                    Some(v) if !v.is_empty() => out.push_str(&v),
                    _ => {
                        return Err(format!("environment variable `{name}` is unset or empty"));
                    }
                }
            }
            // Bare `$VAR` (or trailing `$`) — not an interpolation form.
            _ => out.push('$'),
        }
    }
    Ok(out)
}

/// Convert a parsed YAML node into a `serde_json::Value`, interpolating
/// `${VAR}` in every string scalar along the way. Errors carry the
/// field path relative to the entry root (e.g. `routing.targets[0].model`).
pub(crate) fn yaml_to_json(
    node: &Yaml,
