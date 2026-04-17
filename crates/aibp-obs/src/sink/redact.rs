//! Redaction of a sink's own configured secrets from its delivery-error text.

/// Shortest trailing fragment of a secret [`ErrorRedactor::redact`] treats
/// as that secret cut off by a cap.
const MIN_CUT_PREFIX: usize = 4;

/// The configured values one sink must never surface in its error text, and
/// what each is rendered as instead.
///
/// Delivery errors reach the warn log, `SinkStats::last_error` and, through
/// it, the managed-mode heartbeat's `exporter_health[].last_error`. Their
/// text is not the sink's to control: a receiver can echo a credential back
/// in its response body. So each sink declares the secrets it was
/// configured with and the pipeline scrubs every error through this once,
/// before any of those surfaces reads it.
///
/// Matching is exact, on the configured value: text the receiver wrote is
/// otherwise kept as-is.
#[derive(Debug, Clone, Default)]
pub struct ErrorRedactor {
    /// `(needle, replacement)`, longest needle first so a secret that
    /// contains another is replaced whole.
    rules: Vec<(String, &'static str)>,
}

impl ErrorRedactor {
    /// Redact a configured secret value (a key, a token, a header value)
    /// wherever it appears.
    pub fn secret(mut self, value: &str) -> Self {
        self.push(value.to_string(), "***");
        self
    }

    fn push(&mut self, needle: String, replacement: &'static str) {
        if needle.is_empty() || self.rules.iter().any(|(n, _)| *n == needle) {
            return;
        }
        let at = self
            .rules
            .iter()
            .position(|(n, _)| n.len() < needle.len())
            .unwrap_or(self.rules.len());
        self.rules.insert(at, (needle, replacement));
    }
