//! Secret redaction for `aibp export`.
//!
//! Stored resource documents hold live upstream credentials in the
//! clear — a provider key's `api_key` and per-key request overrides, an
//! MCP / A2A server's `secret`, a guardrail's moderation-service
//! `api_key` / `access_key_secret` / `secret_access_key`, an OTLP
//! exporter's auth `headers`. The default export must never write any of
//! these verbatim: each is replaced with an `${ENV_VAR}` placeholder the
//! resources file interpolates at load time, and the operator populates
//! the variable out of band.
//!
//! The placeholder name is derived deterministically from the entry's
//! identity and the field so it is stable across exports and greppable.
//! It deliberately does **not** start with `AIBP_`: the gateway's
//! config loader owns that prefix (`Environment::with_prefix("AIBP")`),
//! so a secret variable there is read as a configuration override when
//! its first segment names a section, and otherwise warned about on every
//! boot as a variable that overrode nothing. The same reason the e2e
//! harness and the codebase's own `SLS_CRED_…` / `OBJSTORE_CRED_…`
//! conventions keep secret variables off the `AIBP_` prefix.

use serde_json::Value;

/// Namespace every derived secret variable shares. Config-safe (does not
/// begin with the `AIBP_` config-override prefix) and greppable.
pub const SECRET_ENV_PREFIX: &str = "AIBPSECRET";

/// One placeholder emitted in place of a live credential. Collected so
/// the command can print the operator a "set these before loading" list
/// on stderr — never into the file itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretPlaceholder {
    /// Environment variable the resources file now references.
    pub env_var: String,
    /// Resource kind the credential belongs to (`provider_keys`, …).
    pub kind: &'static str,
    /// The entry's file identity (display_name / name).
    pub identity: String,
    /// Human label for the redacted field (e.g. `api_key`, `header x-…`).
    pub field: String,
}

/// Shared context every redaction helper carries: which kind / entry is
/// being redacted, whether to reveal instead of redact, and the sink to
/// record placeholders in. Bundled into one struct so the helpers stay
/// two- to four-argument and the same-typed `kind_token` / `kind` /
/// `identity` strings cannot be transposed at a call site.
pub struct RedactionCtx<'a> {
    /// Uppercased kind token in the env-var name (e.g. `PROVIDER_KEY`).
    pub kind_token: &'a str,
    /// Canonical kind name recorded on the placeholder (`provider_keys`).
    pub kind: &'static str,
    /// The entry's file identity.
    pub identity: &'a str,
    /// Emit the real values inline instead of placeholders.
    pub reveal: bool,
    /// Where recorded placeholders accumulate.
    pub out: &'a mut Vec<SecretPlaceholder>,
}

impl RedactionCtx<'_> {
    /// Record a placeholder and return its interpolation value.
    fn placeholder(&mut self, field_key: &str, field_label: String) -> Value {
        let env_var = secret_var(self.kind_token, self.identity, field_key);
        self.out.push(SecretPlaceholder {
            env_var: env_var.clone(),
            kind: self.kind,
            identity: self.identity.to_string(),
            field: field_label,
        });
        Value::String(format!("${{{env_var}}}"))
    }
}

/// Uppercase a label and replace every non-alphanumeric byte with `_`
/// so it is a legal, stable environment-variable fragment. Not collapsed
/// or trimmed — determinism matters more than prettiness, and the raw
/// shape stays recognizable (`openai-prod` → `OPENAI_PROD`).
pub fn sanitize(label: &str) -> String {
    label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// `AIBPSECRET_<KIND>_<IDENTITY>_<FIELD>` — the derived variable name.
pub fn secret_var(kind_token: &str, identity: &str, field: &str) -> String {
    format!(
        "{SECRET_ENV_PREFIX}_{kind_token}_{}_{}",
        sanitize(identity),
        sanitize(field),
