//! Cross-wire upstream-error `code` derivation.
//!
//! Each upstream provider emits a different error taxonomy:
//!
//! | Wire        | Has structured `code`? | Native `type` examples                    |
//! |-------------|------------------------|-------------------------------------------|
//! | OpenAI      | yes                    | `rate_limit_exceeded`, `invalid_api_key`  |
//! | Anthropic   | no                     | `rate_limit_error`, `overloaded_error`    |
//! | Bedrock     | no                     | `ThrottlingException`, `ValidationException` |
//! | Vertex      | no                     | `RESOURCE_EXHAUSTED`, `PERMISSION_DENIED` (gRPC) |
//! | AzureOpenAI | partial                | mostly OpenAI-shape; quirks for content-policy |
//!
//! Customer SDKs that drive retry strategy switch on `error.code`
//! (e.g. `rate_limit_exceeded` vs `insufficient_quota`). When the
//! upstream doesn't expose a stable string `code` (Anthropic, Bedrock,
//! Vertex), this module derives one from the upstream `type` so the
//! client-side SDK keeps working regardless of which upstream the
//! gateway routed to.
//!
//! Per issue #327, `error.type` itself is **not** derived per-upstream
//! — the DP renders the stable token `"upstream_error"` for any
//! upstream-originated error. The DP acts as a normalising gateway:
//! `error.type` is its closed taxonomy; the upstream's private
//! taxonomy (`upstream_test_fixture`, `ValidationException`, etc.)
//! never reaches the customer. SDKs branch on `error.type ==
//! "upstream_error"` for upstream-class detection and on
//! `error.code` for granular retry routing.
//!
//! Authoritative sources for the input taxonomies:
//! - OpenAI: <https://platform.openai.com/docs/guides/error-codes/api-errors>
//! - Anthropic: <https://docs.anthropic.com/en/api/errors>
//! - Bedrock: <https://docs.aws.amazon.com/bedrock/latest/APIReference/CommonErrors.html>
//!   and per-operation error variants on `InvokeModelError`.
//! - Vertex / Google: <https://cloud.google.com/apis/design/errors>
//!   (canonical gRPC `Status.code` enum).

use aibp_gateway::{UpstreamErrorView, UpstreamWire};

use crate::error::ErrorBody;

/// Customer-visible OpenAI-shape envelope body for an upstream error.
///
/// Caller is responsible for gating on a 4xx status — 5xx and non-4xx
/// upstream errors stay in the generic `upstream_error` envelope.
pub(crate) fn render_openai_envelope(
    view: Option<&UpstreamErrorView>,
    wire: UpstreamWire,
    fallback_message: &str,
) -> ErrorBody {
    let Some(view) = view else {
        return generic(fallback_message);
    };
    let message = view
        .message
        .clone()
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| fallback_message.to_string());
    let upstream_kind = view.kind.as_deref();
    let derived_code = match wire {
        UpstreamWire::OpenAI | UpstreamWire::Unknown => view.code.clone(),
        UpstreamWire::AzureOpenAI => derive_azure_code(upstream_kind),
        UpstreamWire::Anthropic => derive_anthropic_code(upstream_kind),
        UpstreamWire::Bedrock => derive_bedrock_code(upstream_kind),
        UpstreamWire::Vertex => derive_vertex_code(upstream_kind),
    };
    ErrorBody {
        message,
        // Issue #327: `error.type` is the DP's stable taxonomy, NOT
        // the upstream's. Customers branch on
        // `error.type == "upstream_error"` for upstream-class
        // detection; SDK retry granularity comes from `error.code`.
        kind: UPSTREAM_ERROR_TYPE.to_string(),
        param: view.param.clone(),
        // - OpenAI same-wire: pass through the upstream's `code` verbatim.
        // - AzureOpenAI: prefer the derived code when the table has an
        //   explicit Azure-specific mapping (e.g. `DeploymentNotFound`
        //   → `model_not_found`), otherwise pass through the upstream
        //   `code` (Azure shares OpenAI's taxonomy for most codes, so
        //   `rate_limit_exceeded` etc. flow through).
        // - Anthropic / Bedrock / Vertex: the upstream `code` field is
        //   either absent or operator-leaky (Vertex numeric codes
        //   embed internal taxonomy) — only the derived code reaches
        //   the customer.
        code: match wire {
            UpstreamWire::OpenAI => view.code.clone(),
            UpstreamWire::AzureOpenAI => derived_code.or_else(|| view.code.clone()),
            // The Bedrock bridge sets `code` from the Chat Completions
            // endpoint's own `error.code`, or for a context-window overflow
            // it classified; either is more specific than the
            // exception-name table.
            UpstreamWire::Bedrock => view.code.clone().or(derived_code),
            _ => derived_code,
        },
        budget: None,
        policy: None,
    }
}

/// DP-stable `error.type` token surfaced for any upstream-originated
/// error. See module docstring + issue #327.
const UPSTREAM_ERROR_TYPE: &str = "upstream_error";

fn generic(message: &str) -> ErrorBody {
    ErrorBody {
        message: message.to_string(),
        kind: UPSTREAM_ERROR_TYPE.to_string(),
        param: None,
        code: None,
        budget: None,
        policy: None,
    }
}

