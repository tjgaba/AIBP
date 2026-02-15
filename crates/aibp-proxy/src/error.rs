//! Error envelopes for the proxy endpoints.
//!
//! Two on-the-wire envelope shapes — one per inbound protocol:
//!
//! - **OpenAI** (default, used by `/v1/chat/completions` and every other
//!   non-Anthropic endpoint) — spec §3 shape:
//!
//!   ```json
//!   {
//!     "error": {
//!       "message": "…",
//!       "type": "invalid_request_error",
//!       "param": null,
//!       "code": null
//!     }
//!   }
//!   ```
//!
//! - **Anthropic** (used by `/v1/messages` — closes #336). Per
//!   <https://docs.anthropic.com/en/api/errors>:
//!
//!   ```json
//!   {
//!     "type": "error",
//!     "error": {
//!       "type": "…",
//!       "message": "…"
//!     }
//!   }
//!   ```
//!
//!   The nested `error.type` maps from HTTP status onto the
//!   Anthropic SDK's strict `ErrorType` literal
//!   (`invalid_request_error` / `authentication_error` /
//!   `permission_error` / `not_found_error` / `request_too_large` /
//!   `rate_limit_error` / `timeout_error` / `overloaded_error` /
//!   `api_error`). Diverges from the OpenAI envelope's DP-stable
//!   taxonomy because the Anthropic SDK's `ErrorType` is a strict
//!   literal — emitting `"upstream_error"` would silently break
//!   customers branching on `e.body['error']['type']`. See
//!   [`anthropic_kind_from_status`] for the ecosystem-aligned mapping
//!   table.
//!
//! `ProxyError` is the internal error taxonomy; it implements
//! `IntoResponse` for the OpenAI shape so non-Anthropic handlers
//! `?`-propagate without ceremony. `/v1/messages` calls
//! [`ProxyError::into_anthropic_response`] explicitly so the
//! Anthropic shape lands on its responses.

use aibp_gateway::BridgeError;
use aibp_ratelimit::RateLimitError;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;

#[derive(Debug, Serialize, Clone)]
pub struct ErrorEnvelope {
    pub error: ErrorBody,
}

#[derive(Debug, Serialize, Clone)]
pub struct ErrorBody {
    pub message: String,
    /// `error.type` token. Was `&'static str` before #322 — widened to
    /// owned `String` because the type can now reflect an upstream-
    /// derived OpenAI taxonomy token (`rate_limit_exceeded`,
    /// `insufficient_quota`, …) when the error_translate layer maps a
    /// non-OpenAI upstream to OpenAI shape.
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Budget-denial detail (prd-09b §5.8), flattened into the `error`
    /// block on a `budget_exceeded` 429 only. `None` (and thus absent
    /// from the wire) for every other error — upstream-translated
    /// errors, rate limits, validation, etc. — so the bare OpenAI
    /// {message,type,param,code} shape is preserved everywhere else.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub budget: Option<BudgetErrorFields>,
    /// Identity of the rate-limit policy that rejected the request —
    /// present on policy-layer 429s only (AIBP-Cloud#892: with several
    /// policies live, an unattributed 429 is undebuggable). Same
    /// additive convention as `budget`: absent everywhere else.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy: Option<PolicyErrorRef>,
}

/// The `error.policy` block on a policy-layer 429.
#[derive(Debug, Serialize, Clone)]
pub struct PolicyErrorRef {
    pub id: String,
    pub name: String,
}

/// The structured budget fields that `budget_exceeded` 429s lift from
/// the exhausted budget's reason. Flattened into `ErrorBody`. Each field
/// is omitted when the reason does not carry it.
#[derive(Debug, Serialize, Clone)]
pub struct BudgetErrorFields {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit_usd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spent_usd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub period: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub period_resets_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_after_seconds: Option<u64>,
}

impl ErrorEnvelope {
    pub fn new(message: impl Into<String>, kind: impl Into<String>) -> Self {
        Self {
            error: ErrorBody {
                message: message.into(),
                kind: kind.into(),
                param: None,
                code: None,
                budget: None,
                policy: None,
            },
        }
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.error.code = Some(code.into());
        self
    }

    /// Attach the offending policy's identity to the error block. Only
    /// the policy-layer 429 path calls this.
    pub fn with_policy(mut self, id: impl Into<String>, name: impl Into<String>) -> Self {
        self.error.policy = Some(PolicyErrorRef {
            id: id.into(),
            name: name.into(),
        });
        self
    }

    /// Attach the structured budget detail to the error block. Only
    /// the budget_exceeded path calls this.
    pub fn with_budget(mut self, r: &crate::budget::BudgetReason) -> Self {
        self.error.budget = Some(BudgetErrorFields {
            scope: r.scope.clone(),
            scope_ref: r.scope_ref.clone(),
            limit_usd: r.limit_usd.clone(),
            spent_usd: r.spent_usd.clone(),
            period: r.period.clone(),
            period_resets_at: r.period_resets_at.clone(),
            retry_after_seconds: r.retry_after_seconds,
        });
        self
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProxyError {
    /// No usable gateway credential. Carries the credential header that
    /// failed, so the message points at the header to fix.
    #[error("missing or malformed {0} header")]
    MissingAuth(&'static str),
    /// A `header_key` passthrough route saw no gateway key in its configured
    /// header. Named separately from [`ProxyError::MissingAuth`] because on
    /// these routes `Authorization` deliberately carries the caller's own
    /// upstream credential — telling the integrator to fix `Authorization`
    /// points at exactly the wrong header.
    #[error("missing or malformed {0} header (this route's gateway API key header)")]
    MissingRouteAuthHeader(String),
    #[error("invalid API key")]
    InvalidApiKey,
    /// The presented key exists but its `expires_at` deadline has
    /// passed (#933). Deliberately caller-visible as "expired" (not a
    /// generic invalid-key 401): the caller already holds the secret,
    /// so naming the reason leaks nothing and tells them to request a
    /// fresh key instead of debugging a typo.
    #[error("API key has expired")]
    ApiKeyExpired,
    /// The presented key exists but was administratively disabled
    /// (#933). Same disclosure reasoning as [`Self::ApiKeyExpired`].
    #[error("API key has been disabled")]
    ApiKeyDisabled,
    /// The bearer was a JWT whose validation failed: malformed token,
    /// untrusted issuer, bad signature, audience mismatch, or an
    /// unresolvable signing key. Deliberately collapsed into one
    /// caller-visible reason so a probe cannot use the taxonomy as an
    /// oracle for which issuers this gateway trusts; the detailed
    /// reason goes to the auth decision log only.
    #[error("invalid JWT")]
    JwtInvalid,
    /// The JWT's `exp` deadline has passed. Caller-visible as
    /// "expired" for the same reason as [`Self::ApiKeyExpired`]: the
    /// caller already holds the token, and naming the reason tells
    /// them to fetch a fresh one from their identity provider instead
    /// of debugging a rejection.
    #[error("JWT has expired")]
    JwtExpired,
    /// The JWT verified but does not satisfy the trust provider's
    /// `bound_claims` requirements. 403: the caller is authenticated,
    /// just not entitled. (Scope failures are the sibling
    /// [`Self::JwtInsufficientScope`]; both render identically.)
    #[error("JWT does not satisfy the required scopes or claims")]
    JwtClaimsRejected,
    /// The JWT verified but its granted scopes do not cover the trust
    /// provider's `required_scopes`. Split from
    /// [`Self::JwtClaimsRejected`] so the active `/mcp` OAuth surface
    /// can attach an RFC 6750 `insufficient_scope` challenge naming the
    /// scopes this operation needs (AIBP-Cloud#1143) — a scope failure
    /// is curable by re-consenting, a `bound_claims` policy denial is
    /// not, so only the former may carry a challenge. Renders
    /// byte-identically to `JwtClaimsRejected` on the wire (same 403,
    /// `permission_denied` type, `jwt_claims_rejected` code): the `/v1`
    /// contract is unchanged.
    #[error("JWT does not satisfy the required scopes or claims")]
    JwtInsufficientScope { required_scopes: Vec<String> },
    /// The JWT verified but no API key carries a `jwt_subject` equal
    /// to its identity claim. Named explicitly (not a generic invalid
    /// credential) because the fix — binding a key to the identity —
    /// belongs to the gateway operator, and the caller-visible code is
    /// what they'll be shown when onboarding a fleet of agents.
    #[error("no API key is bound to this JWT identity")]
    JwtIdentityUnmapped,
    /// The signing keys for the matched trust provider could not be
    /// fetched (identity provider unreachable and nothing cached).
    /// 503 rather than 401: the token was not judged invalid, the
    /// gateway just cannot verify it right now — retryable.
    #[error("unable to fetch the identity provider's signing keys")]
    JwksUnavailable,
    /// The single-server MCP endpoint could not obtain an upstream token for
    /// the caller from an `oauth2_token_exchange` server's token endpoint.
    #[error("upstream token exchange failed: {0}")]
    McpTokenExchange(aibp_mcp::TokenExchangeFailure),
    #[error("model {0:?} not found")]
    ModelNotFound(String),
    /// A `/v1/videos/{video_id}` id that this gateway could not have
    /// minted — undecodable, or referencing a Model entry that no longer
    /// exists in the snapshot. 404, mirroring how the upstream videos
    /// API treats unknown job ids. The id echoes back verbatim: the
    /// caller supplied it, so it leaks nothing.
    #[error("video {0:?} not found")]
    VideoNotFound(String),
    #[error("API key is not allowed to use model {0:?}")]
    ModelForbidden(String),
    /// The resolved client IP is outside the model's `allowed_cidrs`
    /// allowlist (#557). Caller-visible message is intentionally generic and
    /// MUST NOT echo the configured CIDR ranges — handing back the allowlist
    /// lets a probe enumerate it (mirrors the #153 guardrail-redaction rule).
    /// The model name rides along for operator logs only.
    #[error("Access denied: your client IP is not allowed to access this model")]
    ModelIpRestricted(String),
    /// The resolved client IP is outside the passthrough route's
    /// `source_cidrs` allowlist. Same generic-message rule as
    /// [`Self::ModelIpRestricted`] — never echo the configured ranges; the
    /// route name rides along for operator logs only.
    #[error("Access denied: your client IP is not allowed to access this route")]
    RouteIpRestricted(String),
    /// The caller's API key does not carry the passthrough route in its
    /// `allowed_routes` grants.
    #[error("API key is not allowed to use passthrough route {0:?}")]
    RouteForbidden(String),
    #[error("request payload is invalid: {0}")]
    InvalidRequest(String),
    /// A non-WebSocket request reached the WebSocket-only realtime
    /// endpoint. Carries the upgrade layer's own classification — 400 for
    /// malformed upgrade headers, 426 for a connection that cannot
    /// upgrade, 405 for a HEAD request (axum's `get()` also serves HEAD,
    /// so the extractor's method check is reachable) — plus its
    /// per-variant reason, so the refusal keeps both the status and the
    /// diagnostic the bare rejection used to carry.
    #[error("this endpoint requires a WebSocket upgrade: {detail}")]
    WebSocketUpgradeRequired { status: StatusCode, detail: String },
    #[error("no bridge registered for provider")]
    ProviderUnavailable,
    /// A semantic router could not make its routing decision — the
    /// classifier or embedding call failed — and its failure policy is
    /// `fail`. `reason` is a closed vocabulary; the underlying error,
    /// which can quote the prompt, stays on the router's warn line.
    #[error("semantic router '{router}' could not pick a route ({reason})")]
    SemanticDecisionFailed {
        router: String,
        reason: crate::semantic::DecisionFailure,
    },
    /// Every routing candidate was excluded by the runtime status layer
    /// (all in cooldown or background-unhealthy) and the routing model
    /// is configured with `when_all_unavailable: fail`. Caller-visible as
    /// 503 with a Retry-After hint derived from the nearest cooldown
    /// expiry. See [`aibp_core::WhenAllUnavailablePolicy`].
    #[error("all routing candidates are unavailable")]
    AllCandidatesUnavailable { retry_after_secs: Option<u64> },
    /// Caller-visible message MUST NOT carry the matched-pattern detail.
    /// Per #153, leaking the matched literal back to the caller defeats
    /// the point of an output guardrail (the whole purpose is to keep the
    /// forbidden content from reaching the caller; echoing it in the
    /// error envelope is a partial bypass and lets anyone who can
    /// trigger the guardrail enumerate the policy's blocklist).
    /// Every guardrail-block site builds the redacted public message via
    /// [`guardrail_block_message`] — generic policy wording plus the NAME
    /// of the guardrail that fired (#519 B.4b) — and emits the rich
    /// detail to `tracing` for operators.
    ///
    /// `unavailable` carries the guardrail's bounded failure tag when the
    /// refusal was an AVAILABILITY failure on a `fail_open: false` row —
    /// the screening service was unreachable, or an operator-supplied
    /// script produced no usable verdict — rather than a content decision.
    /// It is the same closed, label-safe vocabulary
    /// `GuardrailVerdict::Block::unavailable` carries, never free text and
    /// never matched content, so it is safe on the wire.
    ///
    /// Keeping the two inside ONE variant is deliberate: `status()`,
    /// `kind()`, and the dispatch-loop predicates must not diverge between
    /// them (a guardrail refusal is a guardrail refusal for retry,
    /// failover and outcome-classification purposes), so the distinction
    /// lives only where it is read by a human or branched on by an SDK —
    /// the message and `error.code`.
    #[error("{message}")]
    ContentFiltered {
        message: String,
        unavailable: Option<String>,
    },
    // Carries the budget document's structured reason. Display forwards
    // its message verbatim (it's already a complete customer sentence —
    // "<scope> budget '<name>' exceeded ($X/period). Resets …"); the
    // structured fields ride along in the 429 error block via
    // `with_budget` (prd-09b §5.8).
    // Boxed: BudgetReason is ~184 bytes; inlining it would make this the
    // largest ProxyError variant and trip clippy::result_large_err across
    // every `Result<_, ProxyError>` in the hot path. The box keeps the
    // enum small (budget denial is rare, so the extra alloc is fine).
    #[error("{}", .0.message)]
    BudgetExceeded(Box<crate::budget::BudgetReason>),
    /// A budget applies to the request, but the environment's budget
    /// policy is `closed` and usage has not reached the control plane for
    /// longer than its grace period, so whether the budget still has room
    /// cannot be known.
    #[error("budget could not be verified: usage has not reached the control plane")]
    BudgetUnverified,
    /// Per RFC 9110 §15.5.14, a request body that exceeds a server-
    /// imposed limit gets a `413 Content Too Large`. The caller-visible
    /// `message` is intentionally bare of the actual incoming size
    /// (the limit is the only stable detail the caller needs). Set by
    /// the body-limit middleware in `lib.rs::enforce_request_body_limit`
    /// when the inbound `Content-Length` exceeds the configured cap.
    #[error("request body exceeds {limit_bytes}-byte limit")]
    RequestTooLarge { limit_bytes: usize },
    #[error(transparent)]
    RateLimit(#[from] RateLimitError),
    /// A policy-layer rate-limit rejection carrying the offending
    /// policy's identity (AIBP-Cloud#892). Same status/type/headers as
    /// [`Self::RateLimit`]; the envelope adds `error.policy` so a
    /// caller hitting one of several live policies can tell which. The
    /// Display form names the policy too, so every path that flattens
    /// this error into a message (routing attempt records, mid-stream
    /// failover, ensemble logs) keeps the attribution.
    #[error("{source} (policy '{policy_name}')")]
    PolicyRateLimit {
        source: RateLimitError,
        policy_id: String,
        policy_name: String,
    },
    #[error(transparent)]
    Bridge(#[from] BridgeError),
}

/// Failure tags for the two refusals the PROXY itself raises on a
/// guardrail's behalf, where no `GuardrailVerdict` exists to carry one.
/// Same closed, label-safe vocabulary as a kind's own tag, and here for
/// the same reason: in both cases the content was never screened, so
/// telling the caller its content violated a policy states something that
/// did not happen.
///
/// `output_buffer_exceeded` — a streamed response outgrew the hold-back
/// cap and the row is fail-closed, so it is refused unscanned. Under
/// `on_buffer_exceeded: fail_open` the same tag is the request's
/// `guardrail_bypassed_reason`: there it means the output scan was skipped.
/// `unscannable_body` — the body could not be walked, so the guardrail was
/// never offered the content to scan.
/// `mask_writeback_failed` — a mask verdict could not be spliced back into
/// the body, so the request is refused rather than forwarded unmasked.
pub(crate) const TAG_OUTPUT_BUFFER_EXCEEDED: &str = "output_buffer_exceeded";
pub(crate) const TAG_UNSCANNABLE_BODY: &str = "unscannable_body";
pub(crate) const TAG_MASK_WRITEBACK_FAILED: &str = "mask_writeback_failed";

/// The caller-visible message for a guardrail `Block` verdict.
///
/// Carries WHICH guardrail fired — `guardrail_name` is operator-assigned
/// metadata, safe to surface (#519 B.4b) — but never the matched-pattern
/// detail (per #153 that detail stays in `tracing` only; echoing it lets
/// callers enumerate the blocklist or extract the blocked output).
/// `side` is `"request"` (input hook) or `"response"` (output hook) — the MCP
/// endpoints pass `"tool call"` / `"tool result"` instead. Every endpoint
/// family builds its rejection text through this helper so the wording can't
/// drift between siblings, even where the envelope differs (422 or an SSE
/// error event on the LLM routes; an `isError` tool result on `/mcp`).
///
/// `unavailable` splits the sentence in two. A guardrail that REFUSED the
/// content and a guardrail that COULD NOT EVALUATE it are the same 422 to
/// every consumer downstream, and until this parameter existed they were
/// also the same sentence — so an operator whose fail-closed row was
/// broken (a screening service down, a script returning a verdict the
/// gateway does not understand) saw their own working policy's message on
/// every single request, with nothing in the response to suggest
/// otherwise. AIBP-Cloud#1365 split the two on the audit event and the
/// metric; this is the third surface, the one the caller actually reads.
/// The tag is named in the text because it is what an operator greps for
/// and what the dashboard shows.
pub(crate) fn guardrail_block_message(
    side: &str,
    guardrail_name: Option<&str>,
    unavailable: Option<&str>,
) -> String {
    match (unavailable, guardrail_name) {
        (Some(tag), Some(name)) => {
            format!("{side} rejected: guardrail '{name}' could not evaluate it ({tag})")
        }
        (Some(tag), None) => format!("{side} rejected: a guardrail could not evaluate it ({tag})"),
        (None, Some(name)) => format!("{side} blocked by content policy (guardrail '{name}')"),
        (None, None) => format!("{side} blocked by content policy"),
    }
}

/// [`guardrail_block_message`] wrapped in the error the LLM handlers
