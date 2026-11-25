//! Error taxonomies used across the gateway.
//!
//! Two public envelopes:
//! - [`ProxyError`] — OpenAI-compatible `{error: {message,type,param,code}}` envelope
//!   returned from the proxy surface (spec §4.1.1).
//! - [`AdminError`] — simple `{error_msg}` envelope returned from the admin surface
//!   (spec §10).
//!
//! Framework-specific `IntoResponse` impls live in the `aibp-proxy` / `aibp-admin`
//! crates so this crate stays dependency-light.

use serde::Serialize;
use thiserror::Error;

/// Errors surfaced on the `:3000` proxy API.
///
/// Each variant carries the information needed to build the OpenAI-compatible
/// response envelope, plus an HTTP status code.
#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("missing or invalid API key")]
    Unauthorized,

    #[error("model `{0}` not found")]
    ModelNotFound(String),

    #[error("API key does not have access to model `{0}`")]
    ModelAccessForbidden(String),

    #[error("request body exceeds limit")]
    PayloadTooLarge,

    #[error("validation failed: {0}")]
    InvalidRequest(String),

    #[error("rate limit exceeded ({scope})")]
    RateLimitExceeded {
        scope: RateLimitScope,
        retry_after_secs: Option<u64>,
    },

    #[error("budget exceeded")]
    BudgetExceeded,

    #[error("request timed out after {0} ms")]
    RequestTimeout(u64),

    #[error("upstream provider error: {0}")]
    ProviderError(String),

    #[error("content policy violation")]
    ContentPolicyViolation,

    #[error("internal error: {0}")]
    Internal(String),
}

/// Which quota was exhausted. Used for the OpenAI error envelope `code` field
/// and to decide which `x-ratelimit-*` headers to emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateLimitScope {
    Requests,
    Tokens,
}

impl std::fmt::Display for RateLimitScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Requests => "requests",
            Self::Tokens => "tokens",
        })
    }
}

impl ProxyError {
    /// HTTP status code per spec §4.
    pub const fn status(&self) -> u16 {
        match self {
            Self::Unauthorized => 401,
            Self::ModelNotFound(_) | Self::InvalidRequest(_) => 400,
            Self::ModelAccessForbidden(_) | Self::ContentPolicyViolation => 403,
            Self::PayloadTooLarge => 413,
            Self::RateLimitExceeded { .. } | Self::BudgetExceeded => 429,
            Self::RequestTimeout(_) => 504,
            Self::ProviderError(_) => 502,
            Self::Internal(_) => 500,
        }
    }

    /// OpenAI `error.type` field.
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::Unauthorized => "invalid_request_error",
            Self::ModelNotFound(_) => "invalid_request_error",
            Self::ModelAccessForbidden(_) => "permission_error",
            Self::PayloadTooLarge => "invalid_request_error",
            Self::InvalidRequest(_) => "invalid_request_error",
            Self::RateLimitExceeded { .. } => "rate_limit_error",
            Self::BudgetExceeded => "billing_error",
            Self::RequestTimeout(_) => "api_error",
            Self::ProviderError(_) => "api_error",
            Self::ContentPolicyViolation => "invalid_request_error",
            Self::Internal(_) => "api_error",
        }
    }
