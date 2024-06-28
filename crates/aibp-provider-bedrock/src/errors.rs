//! Bedrock error classification, shared by every Bedrock operation the
//! bridge calls (InvokeModel, Converse, ConverseStream, the runtime's
//! OpenAI-compatible Chat Completions endpoint, embeddings).
//!
//! The caller receives the upstream's own error message. The exception name
//! decides how the gateway treats the failure: a model timeout is a timeout,
//! a model-side processing failure is an upstream fault worth another
//! target, and a context-window overflow carries the `context_length_exceeded`
//! code clients act on.
//!
//! Reference: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html#API_runtime_InvokeModel_Errors>

use std::time::{Duration, Instant};

use aibp_gateway::{
    truncate_lossy, BridgeError, UpstreamErrorView, UpstreamWire, MAX_UPSTREAM_ERROR_MESSAGE_BYTES,
};
use aws_sdk_bedrockruntime::error::SdkError;
use aws_smithy_runtime_api::client::result::ServiceError;
use aws_smithy_types::error::metadata::ProvideErrorMetadata;

/// Substrings Bedrock's publishers use for a prompt that does not fit the
/// model's context window.
const CONTEXT_WINDOW_MARKERS: &[&str] = &[
    "too many tokens",
    "expected maxLength:",
    "Input is too long",
    "prompt is too long",
    "prompt: length: 1..",
    "Too many input tokens",
];

pub(crate) const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

fn context_window_code(message: &str) -> Option<String> {
    CONTEXT_WINDOW_MARKERS
        .iter()
        .any(|m| message.contains(m))
        .then(|| CONTEXT_LENGTH_EXCEEDED.to_string())
}

/// The AWS exception name, without the namespace suffix the
/// `x-amzn-errortype` header carries (`ValidationException:http://…`).
pub(crate) fn exception_name(raw: &str) -> &str {
    raw.split(':').next().unwrap_or(raw).trim()
}

/// An upstream HTTP error, classified by its AWS exception name.
/// `code` is a code the upstream named itself (the Chat Completions
/// endpoint's OpenAI-shaped `error.code`); a context-window overflow the
/// message describes is classified here when it named none.
pub(crate) fn upstream_error(
    status: u16,
    kind: Option<String>,
    code: Option<String>,
    message: String,
    retry_after: Option<Duration>,
    started: Instant,
) -> BridgeError {
    let message = truncate_lossy(&message, MAX_UPSTREAM_ERROR_MESSAGE_BYTES);
    let kind = kind.map(|k| exception_name(&k).to_string());
    if kind.as_deref() == Some("ModelTimeoutException") {
        return BridgeError::Timeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
            cause: message,
        };
    }
