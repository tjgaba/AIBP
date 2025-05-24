//! The [`Bridge`] trait — what every provider crate implements.
//!
//! A Bridge is the provider-specific adapter between the gateway's
//! normalised [`ChatFormat`] and whichever upstream API shape the vendor
//! requires. Bridges are held in [`crate::hub::Hub`] and selected by the
//! Model's [`aibp_core::Provider`] enum.
//!
//! Responsibilities of a Bridge:
//! - Translate `ChatFormat` → upstream request body
//! - Perform the HTTP call (authorisation, timeouts, retries at transport)
//! - For streaming requests, produce a `Stream<Item = ChatChunk>`
//! - For non-streaming, produce a full [`ChatResponse`]
//! - Surface errors as typed [`BridgeError`] variants so the proxy layer
//!   can map them to consistent OpenAI-style error envelopes
//!
//! The trait is deliberately `async_trait` rather than GATs — ergonomic
//! wins outweigh the boxing cost on the provider path.

use aibp_core::{HeaderVars, Model, ProviderKey};
use async_trait::async_trait;
use futures::stream::BoxStream;
use http::HeaderMap;
use std::time::Duration;

use crate::chat::{ChatChunk, ChatFormat, ChatResponse, EmbeddingRequest, EmbeddingResponse};
use crate::upstream_headers::{CallerIdentity, UpstreamHeaderContext};

/// Maximum number of bytes read from an upstream error response body
/// before attempting JSON envelope parse. Bounds memory and parser cost
/// when an upstream returns something pathological (an HTML error page
/// from a fronting WAF, or an unexpectedly large debug dump).
pub const MAX_UPSTREAM_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Maximum length of the human-readable `message` string carried inside
/// [`BridgeError::UpstreamStatus`]. The full body is parsed into
/// [`UpstreamErrorView`] when JSON-shaped; the truncated string is the
/// fallback shown to clients when parsing fails.
pub const MAX_UPSTREAM_ERROR_MESSAGE_BYTES: usize = 1024;

/// Which wire format the upstream that produced this error speaks. The
/// envelope-rendering layer uses this together with [`UpstreamErrorView`]
/// to decide whether the upstream `kind` / `code` can be forwarded
/// verbatim or needs translation to the client's wire shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamWire {
    /// OpenAI-compatible envelope: `{error:{message,type,code,param}}`.
    OpenAI,
    /// Anthropic envelope: `{type:"error",error:{type,message}}`.
    Anthropic,
    /// Azure OpenAI envelope: OpenAI-like with `error.inner_error.code`
    /// quirks for content policy violations.
    AzureOpenAI,
    /// AWS Bedrock structured error from the strongly-typed SDK; `kind`
    /// carries the AWS exception code (e.g. `"ThrottlingException"`).
    Bedrock,
    /// Vertex AI envelope: `{error:{code:int,message,status}}` where
    /// `status` is the canonical gRPC code string.
    Vertex,
    /// Wire format unknown / not applicable (tests, synthesised errors,
    /// the legacy convenience constructors). Renders as the generic
    /// `upstream_error` envelope with no translation attempt.
    Unknown,
}

/// Structured view of an upstream error envelope, populated by each
/// bridge after best-effort parsing of its provider's known shape.
/// `None` everywhere means parsing failed (non-JSON body, malformed
/// JSON, or unfamiliar envelope shape); callers fall back to the
/// truncated raw message on [`BridgeError::UpstreamStatus::message`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpstreamErrorView {
    /// Provider-native error-type token, unchanged from the upstream
    /// envelope (e.g. Anthropic `"rate_limit_error"`, OpenAI
    /// `"rate_limit_exceeded"`, Bedrock `"ThrottlingException"`).
    pub kind: Option<String>,
    /// Human-readable upstream message, post-parse.
    pub message: Option<String>,
    /// OpenAI envelope only. Other providers populate via the
    /// translation table at render time.
    pub code: Option<String>,
    /// OpenAI envelope only.
    pub param: Option<String>,
}

/// Context carried through the whole request lifecycle.
///
/// The proxy layer fills this in after it has authenticated the request
/// and resolved both the target Model AND its referenced ProviderKey
/// from the [`aibp_core::AibpSnapshot`]. Bridges read from it but
/// do not mutate it.
#[derive(Clone)]
pub struct BridgeContext {
    /// Correlation id propagated into traces and error envelopes.
    pub request_id: String,
    /// The resolved Model — bridges read `model_name` (the upstream
    /// model id) and metadata (timeout, rate_limit) from here.
    pub model: std::sync::Arc<Model>,
    /// The ProviderKey the Model references — bridges read `secret`
    /// (api key) and `api_base` (optional override) from here.
    pub provider_key: std::sync::Arc<ProviderKey>,
    /// Deadline for the entire upstream call. Bridges are expected to
    /// honour this by cancelling any in-flight HTTP request.
    ///
    /// On a streaming dispatch this is the **streaming** budget, which
    /// bounds the connect phase and the gap between chunks rather than
    /// the whole completion. A bridge that answers a streaming request
    /// with a non-streaming upstream leg must use
    /// [`non_streaming_deadline`](Self::non_streaming_deadline) instead.
    pub deadline: Option<Duration>,
    /// The end-to-end budget for a non-streaming upstream call, carried
    /// alongside `deadline` on streaming dispatches.
    ///
    /// A structured-output request on the synthetic-tool route cannot be
    /// streamed — the JSON only exists once the tool call is complete —
    /// so those bridges run the upstream leg non-streaming and render
    /// the result as chunks. Measured against the streaming budget, a
    /// completion that takes longer than one chunk gap is supposed to
    /// would be cut off; this is the budget that call is actually
    /// entitled to. `None` on a non-streaming dispatch, where `deadline`
    /// already is it.
    pub non_streaming_deadline: Option<Duration>,
    /// The authenticated caller, for `${request.api_key.*}` header
    /// templates. Default (all-empty) on calls with no caller behind
    /// them — a background job poll, an internal embedding lookup.
    pub caller: CallerIdentity,
    /// The inbound request's headers, source for the ProviderKey's
    /// `request.forward_client_headers` allowlist. `None` on the same
    /// caller-less paths as above.
    pub client_headers: Option<std::sync::Arc<HeaderMap>>,
    /// Snapshot ids of the resolved Model and ProviderKey, for the
    /// `${model.id}` / `${provider_key.id}` header templates. They are
    /// carried separately because a `Model` / `ProviderKey` value does not
    /// know its own etcd id at runtime — the id lives on the enclosing
    /// `ResourceEntry`, and `Resource::id()` on the value reads an
    /// unpopulated field outside tests.
    pub model_id: String,
    pub provider_key_id: String,
    /// Size of the caller's inbound request body, which media the gateway
    /// downloads for the request counts against together with
    /// `proxy.request_body_limit_bytes`. `0` on caller-less calls.
    pub inbound_body_bytes: usize,
}

/// Print the context without its credentials.
///
/// Two of these fields reach live secrets: `provider_key` carries the
/// gateway's own upstream `api_key`, and `client_headers` the caller's
/// own. A derived `Debug` would put both in any log line that ever
/// formats a context, so the type names them instead of quoting them.
impl std::fmt::Debug for BridgeContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BridgeContext")
            .field("request_id", &self.request_id)
            .field("model", &self.model.display_name)
            .field("provider_key", &self.provider_key.display_name)
            .field("deadline", &self.deadline)
            .field("caller", &self.caller)
            // Names only: the inbound map holds the caller's own
            // `Authorization`, and nothing marks a header sensitive on
            // the way in.
            .field(
                "client_headers",
                &self
                    .client_headers
                    .as_ref()
                    .map(|h| h.keys().map(|k| k.as_str()).collect::<Vec<_>>()),
            )
            .field("model_id", &self.model_id)
            .field("provider_key_id", &self.provider_key_id)
            .finish()
    }
}

impl BridgeContext {
    pub fn new(
        request_id: impl Into<String>,
        model: std::sync::Arc<Model>,
        provider_key: std::sync::Arc<ProviderKey>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            model,
            provider_key,
            deadline: None,
            non_streaming_deadline: None,
            caller: CallerIdentity::default(),
            client_headers: None,
            model_id: String::new(),
            provider_key_id: String::new(),
            inbound_body_bytes: 0,
        }
    }

    pub fn with_inbound_body_bytes(mut self, bytes: usize) -> Self {
        self.inbound_body_bytes = bytes;
        self
    }

    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Record the end-to-end budget a non-streaming call would have got,
    /// for the streaming dispatches whose `deadline` is the smaller
    /// streaming budget. See
    /// [`non_streaming_deadline`](Self::non_streaming_deadline).
    pub fn with_non_streaming_deadline(mut self, deadline: Option<Duration>) -> Self {
        self.non_streaming_deadline = deadline;
        self
    }

    /// The deadline an upstream leg that is *not* streaming should run
    /// under, whichever kind of dispatch this context came from.
    pub fn non_streaming_ctx(&self) -> Self {
        let mut ctx = self.clone();
        // The result is a non-streaming context, which carries its budget
        // in `deadline` alone.
        if let Some(deadline) = ctx.non_streaming_deadline.take() {
            ctx.deadline = Some(deadline);
        }
        ctx
    }

    /// Attach the caller identity and inbound headers the outbound-header
    /// pipeline reads. Dispatch paths with a real client request call this;
    /// leaving it off means no client header is ever forwarded and
    /// `${request.api_key.*}` templates do not resolve.
    pub fn with_client(
        mut self,
        caller: CallerIdentity,
        client_headers: Option<std::sync::Arc<HeaderMap>>,
    ) -> Self {
        self.caller = caller;
        self.client_headers = client_headers;
        self
    }

    /// Attach the snapshot ids of the resolved Model / ProviderKey. See
    /// the field docs for why they cannot be read off the values.
    pub fn with_resource_ids(
        mut self,
        model_id: impl Into<String>,
        provider_key_id: impl Into<String>,
    ) -> Self {
        self.model_id = model_id.into();
        self.provider_key_id = provider_key_id.into();
        self
    }

    /// The context [`crate::upstream_headers::apply_request_headers`] needs
    /// to render `default_headers` templates and forward client headers.
    pub fn header_ctx(&self) -> UpstreamHeaderContext<'_> {
        UpstreamHeaderContext {
            overrides: self.provider_key.request.as_ref(),
            vars: HeaderVars {
                request_id: Some(&self.request_id),
                api_key_id: Some(&self.caller.api_key_id),
                api_key_name: self.caller.api_key_name.as_deref(),
                api_key_team_id: self.caller.team_id.as_deref(),
                api_key_user_id: self.caller.user_id.as_deref(),
                model_id: Some(&self.model_id),
                model_name: Some(&self.model.display_name),
                provider_key_id: Some(&self.provider_key_id),
                provider_key_name: Some(&self.provider_key.display_name),
            },
            client_headers: self.client_headers.as_deref(),
            // A Bridge speaks HTTP to its upstream and owns no header
            // name the shared lists do not already cover.
            surface_blocked: &[],
        }
    }
}

/// `": {cause}"` when a transport-layer cause is known, otherwise empty —
/// keeps the timeout message unchanged for the gateway's own deadlines.
fn timeout_cause_suffix(cause: &str) -> String {
    if cause.is_empty() {
        String::new()
    } else {
        format!(": {cause}")
    }
}

/// A non-chat operation a Bridge may or may not implement.
///
/// The value domain is closed on purpose: it names exactly the three
/// [`Bridge`] methods that ship a default implementation, and it is what
/// [`BridgeError::UnsupportedCapability`] carries. Before it existed the
/// proxy decided the 501 by searching the error's message text for a
/// phrase, so rewording the sentence below would have silently turned a
/// 501 into a 500 with nothing to catch it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BridgeCapability {
    /// [`Bridge::embed`] — `/v1/embeddings`.
    Embeddings,
    /// [`Bridge::complete`] — `/v1/completions`.
    TextCompletions,
    /// [`Bridge::generate_image`] — `/v1/images/generations`.
    ImageGeneration,
    /// [`Bridge::anthropic_messages`] and [`Bridge::anthropic_count_tokens`]
    /// — `/v1/messages` served on the platform's own Claude routes.
    AnthropicMessages,
}

impl BridgeCapability {
    /// The words the client-facing message names this capability by.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Embeddings => "embeddings",
            Self::TextCompletions => "text completions",
            Self::ImageGeneration => "image generation",
            Self::AnthropicMessages => "Anthropic messages",
        }
    }
}

impl std::fmt::Display for BridgeCapability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error surfaced by any Bridge. Each variant maps to a stable
/// client-visible HTTP status and OpenAI-style error code so the proxy
/// layer can translate without further inspection.
#[derive(Debug, thiserror::Error)]
pub enum BridgeError {
    /// An upstream call exceeded a time budget.
    ///
    /// `cause` names the transport-layer reason when reqwest reported one,
    /// and is empty when one of the gateway's own deadlines elapsed. Three
    /// unrelated conditions all satisfy `reqwest::Error::is_timeout()` — a
    /// `connect_timeout`, hyper's request timeout, and the kernel's own
    /// `ETIMEDOUT` on an unanswered SYN — so without the cause they render
    /// as the same sentence and an operator cannot tell "the upstream is
    /// slow" from "we never reached it" (AIBP-Cloud#1093).
    #[error("upstream request timed out after {elapsed_ms}ms{}", timeout_cause_suffix(.cause))]
    Timeout { elapsed_ms: u64, cause: String },
    /// Upstream returned a non-2xx HTTP status. `retry_after` carries
    /// the upstream's `Retry-After` header parsed to a Duration when
    /// present — used by the cooldown layer to honor provider-supplied
    /// backoff hints. Bridges that cannot parse the header (or where
    /// the header is absent) leave this `None`; the cooldown layer
    /// falls back to its configured default in that case.
    /// `message` is a best-effort human-readable string for logs and
    /// the fallback envelope when [`parsed`] is `None`. When [`parsed`]
    /// is `Some`, the envelope-rendering layer (`error_translate`) uses
    /// the structured fields and [`wire`] to produce a client-shape
    /// envelope; `message` is kept around for logs and as a
    /// last-resort fallback if a parsed field is missing.
    #[error("upstream returned HTTP {status}: {message}")]
    UpstreamStatus {
        status: u16,
        message: String,
        /// Boxed to keep [`BridgeError`] small enough that
        /// `Result<_, ProxyError>` doesn't trip `clippy::result_large_err`
        /// once the four optional envelope fields are added.
        parsed: Option<Box<UpstreamErrorView>>,
        wire: UpstreamWire,
        retry_after: Option<Duration>,
    },
    /// A 2xx model answer the gateway could not read. Never retried,
    /// failed over or counted toward cooldown: the upstream already served
    /// — and billed — the call.
    #[error("upstream returned an unparseable body: {0}")]
    UpstreamDecode(String),
    /// A 2xx from a credential token exchange (Azure AAD, Vertex service
    /// account) the gateway could not read. Nothing was served or billed,
    /// so unlike [`UpstreamDecode`](Self::UpstreamDecode) it is retried and
    /// counts toward cooldown like a transport fault.
    #[error("upstream returned an unparseable body: {0}")]
