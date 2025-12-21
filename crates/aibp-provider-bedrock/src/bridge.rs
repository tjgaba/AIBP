//! `BedrockBridge` — family Bridge for [`Adapter::Bedrock`].
//!
//! Multi-publisher dispatch backed by `aws-sdk-bedrockruntime`. The
//! SDK handles SigV4 signing, retries, and (for the streaming
//! follow-up D7.2.b) the binary event-stream framing. Per-publisher
//! request bodies + response decoding live in this crate.
//!
//! **Currently wired:** `anthropic.*` (Claude on Bedrock) chat. Other
//! publishers + streaming surface clear `not yet implemented` errors
//! referencing D7.x follow-ups — see crate-level docs.
//!
//! Credentials: `ProviderKey.api_key` is a JSON-encoded
//! [`BedrockSecret`] whose `auth_type` selects access keys, a Bedrock
//! API key, or the default credential chain, optionally exchanged for a
//! role. The bridge parses it per request (cheap — strings only),
//! resolves the credentials through a cache shared by every request on
//! the same configuration, and constructs a per-call SDK client. `ProviderKey.api_base` (if
//! set) is forwarded as the SDK's `endpoint_url` so operators can
//! point at a private deployment / VPC endpoint.

use aibp_gateway::aws_auth::{AssumeRole, AwsAuth, AwsAuthMode, AwsAuthSpec};
use aibp_gateway::structured_output::{
    response_into_fake_stream_chunks, unwrap_json_tool_call, JSON_TOOL_DESCRIPTION, JSON_TOOL_NAME,
};
use aibp_gateway::{
    Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatDelta, ChatFormat,
    ChatMessage, ChatResponse, EmbeddingObject, EmbeddingRequest, EmbeddingResponse,
    EmbeddingUsage, EmbeddingUsageSource, EmbeddingVector, FinishReason, Role, ServiceTier,
    UpstreamHeaderContext, UsageStats,
};
use async_trait::async_trait;
use aws_credential_types::provider::SharedCredentialsProvider;
use aws_credential_types::Credentials;
use aws_sdk_bedrockruntime::config::{BehaviorVersion, Region};
use aws_sdk_bedrockruntime::error::SdkError;
use aws_sdk_bedrockruntime::primitives::Blob;
use aws_sdk_bedrockruntime::types::error::ConverseStreamOutputError;
use aws_sdk_bedrockruntime::types::{
    AnyToolChoice, AudioBlock, AudioFormat, AudioSource, CachePointBlock, CachePointType, CacheTtl,
    ContentBlock, ContentBlockDelta, ContentBlockStart, ConversationRole, ConverseStreamOutput,
    DocumentBlock, DocumentFormat, DocumentSource, ImageBlock, ImageFormat, ImageSource,
    InferenceConfiguration, JsonSchemaDefinition, Message as BedrockMessage, OutputConfig,
    OutputFormat, OutputFormatStructure, OutputFormatType, ReasoningContentBlock,
    ReasoningContentBlockDelta, SpecificToolChoice, StopReason as SdkStopReason,
    SystemContentBlock, Tool, ToolChoice, ToolConfiguration, ToolInputSchema, ToolResultBlock,
    ToolResultContentBlock, ToolSpecification, ToolUseBlock, VideoBlock, VideoFormat, VideoSource,
};
use aws_sdk_bedrockruntime::Client as BedrockClient;
use base64::Engine as _;
use reqwest::Client as HttpClient;

use aibp_gateway::content_part::{display_uri, translate_user_parts_with, Media, MediaSource};
use aibp_gateway::media_fetch::{
    fetch_media_urls, fetch_media_urls_including_tool_results, Encoding, FetchedMedia,
};
use serde::Deserialize;
use serde_json::value::RawValue;
use std::time::Instant;

use aibp_provider_anthropic::wire::{
    anthropic_needs_fetch, apply_auto_prompt_caching, auto_prompt_caching_ttl, build_request,
    claude_media_kind, message_cache_control, response_into_chat_response,
    retain_cache_control_fields, split_system_with, structured_output_for,
    tool_choice_states_a_preference, tool_message_cache_control,
    translate_reasoning_effort_to_anthropic, write_thinking_budget, AnthropicResponse, MediaUrls,
    StructuredOutput,
};

// Per-`ProviderKey` request override pipeline (#302 §5 / #340). The JSON-body
// transforms reuse the shared primitives the OpenAI / Vertex bridges call;
// `default_headers` and forwarded client headers ride a pre-signing
// interceptor (see [`DefaultHeadersInterceptor`]) so they land inside the
// SigV4-signed canonical request rather than being appended after the
// signature is computed.
use aibp_core::ParamConstraints;
use aibp_provider_openai::overrides::{
    apply_content_list_to_string, apply_default_body_fields, apply_param_constraints,
    apply_param_renames,
};
use aws_sdk_bedrockruntime::config::interceptors::{
    BeforeDeserializationInterceptorContextRef, BeforeTransmitInterceptorContextMut,
};
use aws_sdk_bedrockruntime::config::{ConfigBag, Intercept, RuntimeComponents};
use aws_smithy_runtime_api::box_error::BoxError;

use crate::convert::{document_to_json, json_to_document};
use crate::wire;

/// Anthropic-on-Bedrock body-shape version pin per
/// <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages.html>.
/// Used by the legacy /invoke Anthropic non-stream path
/// ([`BedrockBridge::chat_anthropic`]); the Converse path doesn't
/// need it (the SDK shapes the body).
const BEDROCK_ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";

/// Family Bridge for AWS Bedrock Runtime.
pub struct BedrockBridge {
    /// Static `name()` returned to the Hub. Stable across upgrades so
    /// metrics dashboards keep their existing `provider="bedrock"`
    /// filters working.
    name: &'static str,
    /// HTTP client for the operation the SDK has no call for — the
    /// runtime's OpenAI-compatible Chat Completions endpoint.
    http: HttpClient,
    /// Test-only endpoint URL override. When set, the SDK config's
    /// `endpoint_url` is pinned to this value so wiremock can stand
    /// in for `bedrock-runtime.<region>.amazonaws.com`. Credentials,
    /// region, and SigV4 signing still run normally.
    #[cfg(test)]
    endpoint_url_override: Option<String>,
}

impl BedrockBridge {
    /// Construct a Bedrock bridge with the canonical name
    /// `"bedrock"`. Matches the Adapter enum's wire form.
    pub fn new() -> Self {
        Self {
            name: "bedrock",
            http: aibp_gateway::client_builder()
                .build()
                .unwrap_or_else(|_| HttpClient::new()),
            #[cfg(test)]
            endpoint_url_override: None,
        }
    }

    /// Test-only seam: rewrite the SDK's endpoint URL so wiremock can
    /// stand in for AWS. Credentials / region / SigV4 paths all run
    /// normally; only the host is different.
    #[cfg(test)]
    pub(crate) fn with_endpoint_override(mut self, url: impl Into<String>) -> Self {
        self.endpoint_url_override = Some(url.into());
        self
    }
}

impl Default for BedrockBridge {
    fn default() -> Self {
        Self::new()
    }
}

/// The set of Bedrock publishers the bridge will dispatch to.
/// Public so cp-api / dashboard can surface "which Bedrock
/// publishers are supported" without re-deriving the list from the
/// model id parser.
///
/// New publishers MUST be handled in [`BedrockPublisher::from_model_id`]
/// and the per-publisher request builder match in `chat` /
/// `chat_stream`.
///
/// Source: AWS Bedrock model catalog
/// <https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html>.
///
/// **MVP coverage** (the variants with per-publisher dispatch already
/// planned in D7.2 / D7.3 / D7.4):
///
/// - [`Self::Anthropic`] — `anthropic.claude-*` (wired in this PR)
/// - [`Self::Meta`] — `meta.llama*` (D7.3)
/// - [`Self::Mistral`] — `mistral.*` (D7.4)
/// - [`Self::AmazonTitan`] — `amazon.titan-*` (D7.4)
/// - [`Self::AmazonNova`] — `amazon.nova-*` (D7.4)
/// - [`Self::Cohere`] — `cohere.command*` (D7.4)
/// - [`Self::Ai21`] — `ai21.jamba-*` (D7.4)
///
/// **Catch-all** ([`Self::Other`]) — every other Bedrock publisher
/// AWS hosts but we haven't pinned wire-shape dispatch for yet:
/// DeepSeek, Writer (Palmyra), Stability AI, Google (Gemma on
/// Bedrock), NVIDIA, Qwen, Moonshot AI, MiniMax, Z.AI, TwelveLabs,
/// OpenAI (gpt-oss on Bedrock). Resolver returns `Other` for these
/// so a customer registering e.g. `deepseek.r1-v1:0` doesn't get a
/// confusing "publisher unknown" at registration time — the bridge
/// knows it's a Bedrock id, dispatch just isn't wired yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BedrockPublisher {
    /// `anthropic.claude-*` — Claude on Bedrock. Wire shape is
    /// Anthropic Messages with `anthropic_version: "bedrock-2023-05-31"`
    /// in the body (not header).
    Anthropic,
    /// `meta.llama*` — Llama 3 / 3.1 / 3.2 / 3.3 on Bedrock. Flat
    /// `prompt / max_gen_len / temperature` body shape.
    Meta,
    /// `mistral.mistral-*` / `mistral.mixtral-*` — Mistral on Bedrock.
    Mistral,
    /// `amazon.titan-*` — Titan Text / Embed. Uses
    /// `inputText + textGenerationConfig` body shape.
    AmazonTitan,
    /// `amazon.nova-*` — Nova Pro / Nova Lite / Nova Micro. Uses
    /// Converse API natively.
    AmazonNova,
    /// `cohere.command-*` — Cohere Command R / R+ on Bedrock.
    Cohere,
    /// `ai21.jamba-*` — AI21 Jamba on Bedrock.
    Ai21,
    /// Recognized Bedrock publisher we haven't wired per-publisher
    /// dispatch for yet. Includes DeepSeek, Writer, Stability AI,
    /// Google Gemma, NVIDIA, Qwen, Moonshot AI, MiniMax, Z.AI,
    /// TwelveLabs, OpenAI gpt-oss. `chat()` returns
    /// `BridgeError::Config("not yet implemented")` referencing
    /// #302 Phase G follow-ups.
    Other,
}

/// Publisher tags recognized as second-segment (or first-after-region)
/// Bedrock-catalog identifiers.
const KNOWN_PUBLISHER_TAGS: &[&str] = &[
    // MVP publishers (per-publisher dispatch planned in D7.2/3/4)
    "anthropic",
    "meta",
    "mistral",
    "amazon",
    "cohere",
    "ai21",
    // Other catalog publishers (resolve to BedrockPublisher::Other
    // until per-publisher dispatch lands)
    "deepseek",
    "writer",
    "stability",
    "google",
    "nvidia",
    "qwen",
    "moonshotai",
    "moonshot",
    "minimaxai",
    "minimax",
    "zai-org",
    "zai",
    "twelvelabs",
    "openai",
    "xai",
];

impl BedrockPublisher {
    /// Resolve the publisher from the Bedrock model id, tolerating
    /// cross-region inference profile prefixes (`us.`, `eu.`, `apac.`,
    /// `global.`, `us-gov.`, `au.`, `ca.`, `jp.`, …) — see
    /// [`strip_region_prefix`] for the exact rule.
    pub fn from_model_id(model_id: &str) -> Option<Self> {
        let stripped = strip_region_prefix(capability_id(model_id));
        let (publisher_tag, _rest) = stripped.split_once('.')?;
        let tag_lower = publisher_tag.to_ascii_lowercase();
        let body_lower = stripped.to_ascii_lowercase();

        Some(match tag_lower.as_str() {
            "anthropic" => Self::Anthropic,
            "meta" => Self::Meta,
            "mistral" => Self::Mistral,
            "amazon" if body_lower.starts_with("amazon.nova-") => Self::AmazonNova,
            "amazon" if body_lower.starts_with("amazon.titan-") => Self::AmazonTitan,
            "amazon" => Self::Other,
            "cohere" => Self::Cohere,
            "ai21" => Self::Ai21,
            "deepseek" | "writer" | "stability" | "google" | "nvidia" | "qwen" | "moonshotai"
            | "moonshot" | "minimaxai" | "minimax" | "zai-org" | "zai" | "twelvelabs"
            | "openai" | "xai" => Self::Other,
            _ => return None,
        })
    }

    /// Human-readable name. Was used by the old "publisher-not-
    /// implemented" error path; kept after Phase G Step 3's Converse
    /// dispatch wiring made the legacy path obsolete because the same
    /// label is still useful for telemetry tagging follow-ups.
    #[allow(dead_code)]
    fn name(&self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Meta => "meta",
            Self::Mistral => "mistral",
            Self::AmazonTitan => "amazon.titan",
            Self::AmazonNova => "amazon.nova",
            Self::Cohere => "cohere",
            Self::Ai21 => "ai21",
            Self::Other => "<unspecified>",
        }
    }
}

/// The model id a Bedrock ARN carries in its last path segment — an
/// inference-profile ARN ends in the profile id (`us.anthropic.claude-…`).
/// An application inference profile or provisioned throughput ARN ends in
/// an opaque id, which names no publisher. A bare model id is unchanged.
pub(crate) fn capability_id(model_id: &str) -> &str {
    if is_arn(model_id) {
        model_id.rsplit('/').next().unwrap_or(model_id)
    } else {
        model_id
    }
}

pub(crate) fn is_arn(model_id: &str) -> bool {
    model_id.starts_with("arn:")
}

/// Resolve the publisher of the model a request dispatches to. An ARN whose
/// last segment names no publisher (an application inference profile, a
/// provisioned throughput) is still a Bedrock model, and is served by
/// Converse, which needs no publisher; any other unrecognised id is a
/// misconfigured model and is refused without spending a retry.
fn resolve_publisher(upstream_id: &str) -> Result<Option<BedrockPublisher>, BridgeError> {
    match BedrockPublisher::from_model_id(upstream_id) {
        Some(p) => Ok(Some(p)),
        None if is_arn(upstream_id) => Ok(None),
        None => Err(BridgeError::InvalidUpstreamConfig(format!(
            "bedrock publisher unknown for model id {upstream_id:?}; \
             expected a Bedrock model id such as anthropic.claude-* / meta.llama* / \
             amazon.nova-* / openai.* / xai.* (optionally prefixed with a cross-region \
             inference profile like us. / eu. / global.), or a Bedrock ARN"
        ))),
    }
}

/// Strip a leading cross-region inference profile prefix.
///
/// Rather than hardcode AWS's region list (which grows over time),
/// this strips any leading 2–7 char `[a-z0-9-]` token that is
/// immediately followed by a known publisher tag. That covers every
/// documented cross-region prefix without a code change when AWS adds
/// a new region: `us.`, `eu.`, `apac.`, `global.`, `us-gov.`, `au.`
/// (Australia), `ca.` (Canada), `jp.` (Japan), … The publisher-tag
/// gate means a token that isn't a real prefix (no known publisher
/// after it) is left untouched, so a plain `anthropic.claude-…` id is
/// never mangled.
pub(crate) fn strip_region_prefix(model_id: &str) -> &str {
    let Some((maybe_region, rest)) = model_id.split_once('.') else {
        return model_id;
    };
    let len = maybe_region.len();
    if !(2..=7).contains(&len) {
        return model_id;
    }
    if !maybe_region
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return model_id;
    }
    let next_tag = rest.split('.').next().unwrap_or("").to_ascii_lowercase();
    if KNOWN_PUBLISHER_TAGS.contains(&next_tag.as_str()) {
        rest
    } else {
        model_id
    }
}

/// Schema for `ProviderKey.api_key` on a Bedrock provider key.
///
/// The secret is a JSON object. `auth_type` selects how requests
/// authenticate, and decides which other fields belong:
///
/// - `access_key` (the default when absent): `access_key_id` and
///   `secret_access_key`, optionally `session_token`.
/// - `api_key`: `api_key`, a Bedrock API key sent as a bearer token.
/// - `default_chain`: no credential fields — the gateway's own AWS
///   environment supplies them (environment variables, web identity,
///   the ECS container endpoint, the instance profile).
///
/// `role_arn` (with optional `external_id` and `role_session_name`)
/// exchanges the `access_key` or `default_chain` credentials for that
/// role through `sts:AssumeRole`. `region` is required in every mode.
/// A field that belongs to another mode is a configuration error, so a
/// mode is never chosen by which fields happen to be present.
///
/// `endpoint_url` is intentionally NOT in here — that goes in
/// `ProviderKey.api_base` so the cp-api validator can apply normal
/// URL-shape rules.
#[derive(Debug, Clone)]
pub(crate) struct BedrockSecret {
    pub(crate) auth: AwsAuthSpec,
}

#[derive(Deserialize)]
struct RawBedrockSecret {
    #[serde(default)]
    auth_type: Option<String>,
    #[serde(default)]
    access_key_id: Option<String>,
    #[serde(default)]
    secret_access_key: Option<String>,
    #[serde(default)]
    session_token: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    role_arn: Option<String>,
    #[serde(default)]
    external_id: Option<String>,
    #[serde(default)]
    role_session_name: Option<String>,
    region: String,
}

const SECRET_SHAPE: &str = "{auth_type?, access_key_id, secret_access_key, session_token?, \
     api_key, role_arn?, external_id?, role_session_name?, region}";

fn secret_error(detail: &str) -> BridgeError {
    BridgeError::InvalidUpstreamCredentials(format!("bedrock provider_key.api_key {detail}"))
}

impl BedrockSecret {
    /// Parse and validate the JSON-encoded credential blob. Audit M1:
    /// error messages here MUST NOT echo the raw secret content — only
    /// field names and generic shape errors.
    pub(crate) fn parse(secret: &str) -> Result<Self, BridgeError> {
        if secret.trim().is_empty() {
            return Err(secret_error(&format!(
                "is empty — expected JSON {SECRET_SHAPE}"
            )));
        }
        // Intentionally do NOT include the underlying serde error
        // message — it can leak partial secret contents (e.g.
        // "invalid character 'X' at position N" reveals what's
        // in the JSON).
        let raw = serde_json::from_str::<RawBedrockSecret>(secret)
            .map_err(|_e| secret_error(&format!("must be valid JSON: {SECRET_SHAPE}")))?;
        let reject = |present: bool, field: &str, mode: &str| {
            if present {
                Err(secret_error(&format!(
                    "carries `{field}`, which does not apply to auth_type \"{mode}\""
                )))
            } else {
                Ok(())
            }
        };
        let auth_type = raw.auth_type.as_deref().unwrap_or("access_key");
        let mode = match auth_type {
            "access_key" => {
                reject(raw.api_key.is_some(), "api_key", auth_type)?;
                let (Some(access_key_id), Some(secret_access_key)) =
                    (raw.access_key_id, raw.secret_access_key)
                else {
                    return Err(secret_error(
                        "auth_type \"access_key\" requires `access_key_id` and `secret_access_key`",
                    ));
                };
                AwsAuthMode::AccessKey {
                    access_key_id,
                    secret_access_key,
                    session_token: raw.session_token,
                }
            }
            "api_key" => {
                for (present, field) in [
                    (raw.access_key_id.is_some(), "access_key_id"),
                    (raw.secret_access_key.is_some(), "secret_access_key"),
                    (raw.session_token.is_some(), "session_token"),
                    (raw.role_arn.is_some(), "role_arn"),
                    (raw.external_id.is_some(), "external_id"),
                    (raw.role_session_name.is_some(), "role_session_name"),
                ] {
                    reject(present, field, auth_type)?;
                }
                match raw.api_key {
                    Some(key) if !key.trim().is_empty() => AwsAuthMode::ApiKey(key),
                    _ => {
                        return Err(secret_error(
                            "auth_type \"api_key\" requires a non-empty `api_key`",
                        ))
                    }
                }
            }
            "default_chain" => {
                for (present, field) in [
                    (raw.access_key_id.is_some(), "access_key_id"),
                    (raw.secret_access_key.is_some(), "secret_access_key"),
                    (raw.session_token.is_some(), "session_token"),
                    (raw.api_key.is_some(), "api_key"),
                ] {
                    reject(present, field, auth_type)?;
                }
                AwsAuthMode::DefaultChain
            }
            _ => {
                return Err(secret_error(
                    "has an unknown `auth_type` — expected \"access_key\", \"api_key\" or \
                     \"default_chain\"",
                ))
            }
        };
        let assume_role = match raw.role_arn {
            Some(role_arn) if !role_arn.trim().is_empty() => Some(AssumeRole {
                role_arn,
                external_id: raw.external_id,
                role_session_name: raw.role_session_name,
            }),
            Some(_) => return Err(secret_error("has an empty `role_arn`")),
            None => {
                for (present, field) in [
                    (raw.external_id.is_some(), "external_id"),
                    (raw.role_session_name.is_some(), "role_session_name"),
                ] {
                    if present {
                        return Err(secret_error(&format!("sets `{field}` without `role_arn`")));
                    }
                }
                None
            }
        };
        Ok(Self {
            auth: AwsAuthSpec {
                mode,
                assume_role,
                region: raw.region,
            },
        })
    }

    pub(crate) fn region(&self) -> &str {
        &self.auth.region
    }
}

/// The HTTP stack every Bedrock SDK client is built on.
///
/// One pool for the process is right for the gateway, which runs a
/// single tokio runtime for as long as it lives. It is wrong for this
/// crate's test binary, where each `#[tokio::test]` owns a runtime and
/// drops it while the process-wide pool keeps the connections that were
/// spawned on it. A later test handed such a connection gets hyper's
/// `DispatchGone` — "runtime dropped the dispatch task" — which arrives
/// here as a transport error in place of whatever the upstream
/// answered. Under test, therefore, one pool per client.
#[cfg(not(test))]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aibp_gateway::upstream_tls::aws_http_client()
}

#[cfg(test)]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aibp_gateway::upstream_tls::build_aws_http_client()
}

/// What one request authenticates with, resolved before it is built.
pub(crate) enum RequestAuth {
    /// A Bedrock API key: `Authorization: Bearer`, no SigV4.
    Bearer(String),
    /// SigV4 with these credentials.
    SigV4(Credentials),
}

impl BedrockSecret {
    /// The credentials this request signs with, or the bearer token it
    /// carries. Fetched credentials (default chain, AssumeRole) come from a
    /// cache shared by every request on the same configuration, so this
    /// reaches AWS only when they are missing or about to expire.
    pub(crate) async fn request_auth(
        &self,
        deadline: Option<std::time::Duration>,
    ) -> Result<RequestAuth, BridgeError> {
        use aws_credential_types::provider::error::CredentialsError;
        use aws_credential_types::provider::ProvideCredentials as _;
        if self.region().trim().is_empty() {
            return Err(BridgeError::InvalidUpstreamConfig(
                "bedrock provider_key.api_key.region is empty — \
                 AWS Bedrock dispatch is region-keyed and requires e.g. \"us-west-2\""
                    .into(),
            ));
        }
        let provider = match aibp_gateway::aws_auth::resolve(&self.auth) {
            AwsAuth::Bearer(token) => return Ok(RequestAuth::Bearer(token)),
            AwsAuth::SigV4(provider) => provider,
        };
        let started = Instant::now();
        let timed_out = |cause: &str| BridgeError::Timeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
            cause: cause.to_string(),
        };
        let fetched = match deadline {
            Some(d) => tokio::time::timeout(d, provider.provide_credentials())
                .await
                .map_err(|_| timed_out(""))?,
            None => provider.provide_credentials().await,
        };
        // The cause is in the gateway log, not in the caller's error: an
        // STS refusal names the gateway's own account and role.
        fetched.map(RequestAuth::SigV4).map_err(|e| {
            let msg = format!(
                "bedrock: could not obtain AWS credentials for auth_type \"{}\"{} — \
                 the gateway log has the cause",
                self.auth.mode_name(),
                if self.auth.assume_role.is_some() {
                    " with role_arn"
                } else {
                    ""
                },
            );
            match e {
                // Missing or refused credentials: the configuration's to fix.
                e if aibp_gateway::aws_auth::credentials_refused(&e) => {
                    BridgeError::InvalidUpstreamCredentials(msg)
                }
                CredentialsError::ProviderTimedOut(_) => timed_out("obtaining AWS credentials"),
                // A credential service that failed (STS 5xx, IMDS
                // unreachable) may answer the next attempt.
                _ => BridgeError::Transport(msg),
            }
        })
    }
}

/// The headers that authenticate a request the SDK has no operation for:
/// the bearer token, or the SigV4 signature over `method`, `url`, `headers`
/// and `body` (service `bedrock`).
pub(crate) fn auth_headers(
    auth: &RequestAuth,
    region: &str,
    url: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> Result<Vec<(String, String)>, BridgeError> {
    let creds = match auth {
        RequestAuth::Bearer(token) => {
            return Ok(vec![(
                "authorization".to_string(),
                format!("Bearer {token}"),
            )])
        }
        RequestAuth::SigV4(creds) => creds,
    };
    let identity = creds.clone().into();
    let params = aws_sigv4::sign::v4::SigningParams::builder()
        .identity(&identity)
        .region(region)
        .name("bedrock")
        .time(std::time::SystemTime::now())
        .settings(aws_sigv4::http_request::SigningSettings::default())
        .build()
        .map_err(|e| BridgeError::Config(format!("bedrock: build signing params: {e}")))?
        .into();
    let signable = aws_sigv4::http_request::SignableRequest::new(
        "POST",
        url,
        headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
        aws_sigv4::http_request::SignableBody::Bytes(body),
    )
    .map_err(|e| BridgeError::InvalidUpstreamConfig(format!("bedrock endpoint {url:?}: {e}")))?;
    let (instructions, _) = aws_sigv4::http_request::sign(signable, &params)
        .map_err(|e| BridgeError::Config(format!("bedrock: sign request: {e}")))?
        .into_parts();
    Ok(instructions
        .headers()
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect())
}

/// Build a Bedrock SDK Client from the resolved authentication plus the
/// optional endpoint override.
fn build_client(
    auth: &RequestAuth,
    region: &str,
    endpoint_url: Option<&str>,
    hdr: &UpstreamHeaderContext<'_>,
    claude: bool,
    deadline: Option<std::time::Duration>,
) -> Result<BedrockClient, BridgeError> {
    // The SDK enforces the deadlines the other bridges get from
    // `tokio::time::timeout` wrappers: the shared `upstream.connect_timeout`
    // bounds the dial (explicitly disabled when the operator set `0`, or
    // the SDK's default plugins would quietly restore their own 3.1 s),
    // and the resolved per-request deadline cancels the whole operation
    // (SdkError::TimeoutError → BridgeError::Timeout in `map_sdk_error`).
    // Without an operation timeout nothing bounds the call after connect —
    // a silent upstream holds the request open past the model's `timeout`,
    // which used to matter only for post-hoc error relabelling.
    // `operation_timeout` covers send + response headers for
    // converse_stream (the event-stream body is bounded per-chunk by the
    // proxy's read-timeout wrapper, same as every other bridge) and the
    // full body read for non-streaming operations.
    let mut timeouts = aws_smithy_types::timeout::TimeoutConfig::builder();
    match aibp_gateway::upstream_http::config().connect_timeout {
        Some(d) => timeouts = timeouts.connect_timeout(d),
        None => timeouts = timeouts.disable_connect_timeout(),
    }
    if let Some(d) = deadline {
        timeouts = timeouts.operation_timeout(d);
    }
    let mut builder = aws_config::SdkConfig::builder()
        .behavior_version(BehaviorVersion::latest())
        .region(Region::new(region.to_string()))
        .timeout_config(timeouts.build())
        // The HTTP stack carrying `upstream.tls.ca_file`, so a
        // Bedrock-compatible endpoint behind a private CA is reachable
        // on the same setting every other upstream uses. Shared across
        // the process in production; see `sdk_http_client`.
        .http_client(sdk_http_client())
        // Retries belong to the gateway's own budget
        // (`routing::effective_retries`), which emits per-attempt telemetry
        // and honours per-model config. Left at its default the SDK would
        // add a hidden standard-mode retry layer (3 attempts) underneath,
        // grinding the upstream invisibly — no other bridge's HTTP client
        // retries on its own.
        .retry_config(aws_smithy_types::retry::RetryConfig::disabled())
        .sleep_impl(aws_smithy_async::rt::sleep::SharedAsyncSleep::new(
            aws_smithy_async::rt::sleep::TokioSleep::new(),
        ));
    if let RequestAuth::SigV4(creds) = auth {
        builder = builder.credentials_provider(SharedCredentialsProvider::new(creds.clone()));
    }
    if let Some(url) = endpoint_url {
        builder = builder.endpoint_url(url);
    }
    let sdk_cfg = builder.build();

    // Register the extra-headers interceptor only when the PK actually
    // contributes (non-SigV4-owned) headers, so the common no-override path
    // builds the client byte-for-byte as before. The interceptor injects at
    // `modify_before_signing`, so the headers are covered by the SigV4
    // signature (#340).
    let mut conf = aws_sdk_bedrockruntime::config::Builder::from(&sdk_cfg);
    if let RequestAuth::Bearer(token) = auth {
        conf = conf
            .bearer_token(aws_sdk_bedrockruntime::config::Token::new(
                token.clone(),
                None,
            ))
            .auth_scheme_preference([
                aws_smithy_runtime_api::client::auth::http::HTTP_BEARER_AUTH_SCHEME_ID,
            ]);
    }
    let headers = filtered_extra_headers(hdr, claude);
    if !headers.is_empty() {
        conf = conf.interceptor(DefaultHeadersInterceptor { headers });
    }
    conf = conf.interceptor(ResponseHeadersInterceptor);
    Ok(BedrockClient::from_conf(conf.build()))
}

/// Resolve the ProviderKey's extra headers (rendered `default_headers` plus
/// forwarded client headers) and drop the SigV4-owned names
/// ([`wire::reserved_sigv4_headers`]) before they reach the signing
/// interceptor. Matching is case-insensitive (HTTP header names are).
///
/// This is the ONE place SigV4's inputs are protected. Everywhere else in
/// the gateway an operator who names a header on a specific upstream gets
/// it, credential slots included — but here the signer DERIVES
/// `authorization` and the `x-amz-*` inputs from the canonical request, so
/// a supplied value does not authenticate anyone: it either loses to the
/// signer or breaks the signature. The interceptor that consumes this list
/// is FIRST-WINS (see `intercept` below), the opposite of every other
/// delivery site, so the value would vanish with no failure to look at.
/// It is dropped here instead, with a warning, so the operator can see it.
///
/// For Claude, `anthropic-beta` is dropped too: Bedrock reads Claude's
/// betas from the body, and its paths carry these values there (see
/// [`header_betas`]).
fn filtered_extra_headers(hdr: &UpstreamHeaderContext<'_>, claude: bool) -> Vec<(String, String)> {
    let reserved = wire::reserved_sigv4_headers();
    // An operator's `default_headers` entry is a standing misconfiguration
    // and warns. A forwarded CLIENT header is not — the caller chooses
    // whether to send one, so a warning there is a log-volume lever in the
    // caller's hand rather than something the operator can act on.
    let forwarded = aibp_gateway::ForwardedClientHeaders::resolve(hdr);
    aibp_gateway::resolve_extra_headers(hdr)
        .into_iter()
        .filter(|(name, _)| !(claude && name.as_str() == ANTHROPIC_BETA))
        .filter(|(name, _)| {
            if reserved.contains(&name.as_str()) {
                let dropped = "header not sent to a Bedrock upstream: AWS SigV4 derives \
                               this header from the request it signs, so a supplied \
                               value would break the signature rather than reach the \
                               upstream";
                if forwarded.claims(name.as_str()) {
                    tracing::debug!(header = %name, "{dropped}");
                } else {
                    tracing::warn!(header = %name, "{dropped}");
                }
                return false;
            }
            true
        })
        .map(|(name, value)| {
            (
                name.as_str().to_string(),
                String::from_utf8_lossy(value.as_bytes()).into_owned(),
            )
        })
        .collect()
}

const ANTHROPIC_BETA: &str = "anthropic-beta";

/// The `anthropic-beta` values the ProviderKey's headers carry — its
/// `default_headers` and a client header `forward_client_headers` admits.
/// No `anthropic-beta` header is sent to Claude on Bedrock, which reads
/// betas from the body, so a Claude request carries these in
/// `anthropic_beta`, filtered to the ones Bedrock takes like the caller's
/// own.
pub(crate) fn header_betas(ctx: &BridgeContext) -> Vec<String> {
    let mut headers = http::HeaderMap::new();
    for (name, value) in aibp_gateway::resolve_extra_headers(&ctx.header_ctx()) {
        if name.as_str() == ANTHROPIC_BETA {
            headers.append(name, value);
        }
    }
    aibp_provider_anthropic::platform::header_betas(Some(&headers))
}

/// Add `betas` to a Claude body's `anthropic_beta`, ahead of
/// [`aibp_provider_anthropic::platform::retain_bedrock_betas`]. A single
/// string there is read as a one-value list.
fn fold_betas(obj: &mut serde_json::Map<String, serde_json::Value>, betas: Vec<String>) {
    if betas.is_empty() {
        return;
    }
    let mut list = match obj.remove("anthropic_beta") {
        Some(serde_json::Value::Array(list)) => list,
        Some(serde_json::Value::String(one)) => vec![serde_json::Value::String(one)],
        _ => Vec::new(),
    };
    list.extend(betas.into_iter().map(serde_json::Value::String));
    obj.insert("anthropic_beta".to_string(), serde_json::Value::Array(list));
}

/// Apply the per-`ProviderKey` request/response **body** override pipeline to
/// an already-serialized JSON body, mirroring `OpenAiBridge`'s order:
/// `param_renames` -> `param_constraints` -> `default_body_fields` ->
/// (`content_list_to_string`, when the response override sets it). Header
/// overrides are NOT applied here — Bedrock signs via the AWS SDK, so
/// `default_headers` ride [`DefaultHeadersInterceptor`] instead.
///
/// Only the `invoke_model` (Anthropic) path carries a JSON body; the Converse
/// path builds its request through the SDK's typed `InferenceConfiguration`
/// builder, which has no JSON body for these top-level-key transforms to act
/// on. (`param_constraints`'s temperature clamp IS still re-applied on the
/// Converse path via `build_inference_config` — see #463 — but `param_renames`
/// / `default_body_fields` / `content_list_to_string` have no Converse target.)
pub(crate) fn apply_body_overrides(body: &mut serde_json::Value, ctx: &BridgeContext) {
    if let Some(r) = ctx.provider_key.request.as_ref() {
        apply_param_renames(body, &r.param_renames);
        if let Some(constraints) = &r.param_constraints {
            apply_param_constraints(body, constraints);
        }
        apply_default_body_fields(body, &r.default_body_fields);
    }
    if ctx
        .provider_key
        .response
        .as_ref()
        .is_some_and(|r| r.content_list_to_string)
    {
        apply_content_list_to_string(body);
    }
}

/// Injects `request.default_headers` into the outbound Bedrock request at
/// `modify_before_signing`, so the headers are part of the SigV4-signed
/// canonical request (#302 §5 / #340). The header list is pre-filtered by
/// [`filtered_default_headers`] (SigV4-owned names removed) at construction.
/// A header already present on the request is left untouched (the SDK / caller
/// wins); names or values that fail header parsing are skipped silently — the
/// block came from cp-api validation and an unparseable entry is a config
/// error one layer up, not a runtime failure the dispatch should hard-fail on.
#[derive(Debug)]
struct DefaultHeadersInterceptor {
    headers: Vec<(String, String)>,
}

impl Intercept for DefaultHeadersInterceptor {
    fn name(&self) -> &'static str {
        "AibpBedrockDefaultHeaders"
    }

    fn modify_before_signing(
        &self,
        context: &mut BeforeTransmitInterceptorContextMut<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let request = context.request_mut();
        for (name, value) in &self.headers {
            if request.headers().contains_key(name.as_str()) {
                continue;
            }
            // `try_insert` returns Err on a non-ASCII name / non-UTF-8 value;
            // we already guarded `contains_key`, so a parse failure just skips
            // this one entry rather than failing the whole request.
            let _ = request
                .headers_mut()
                .try_insert(name.clone(), value.clone());
        }
        Ok(())
    }
}

/// Re-serializes the Converse body with sorted keys before signing. Smithy
/// `Document` objects (and `requestMetadata`) are `HashMap`s, so tool
/// schemas, `toolUse.input` and `additionalModelRequestFields` otherwise
/// change key order per request and Bedrock prompt caching (exact prefix
/// match, tools first) never hits.
///
/// Runs once before the retry loop, not per attempt: the SDK checkpoints
/// the request right after this hook, so every attempt signs and sends the
/// rewritten bytes and the original body is not kept alongside them.
///
/// Reference: <https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html>
///
/// It also writes the caller's `temperature` / `top_p` into
/// `inferenceConfig` exactly: the SDK types those slots as `f32`, which
/// would send a client's `0.7` as `0.699999988079071`.
#[derive(Debug, Default, Clone, Copy)]
struct StableJsonBodyInterceptor {
    sampling: ExactSampling,
}

/// The `inferenceConfig` sampling values as the caller sent them.
#[derive(Debug, Default, Clone, Copy)]
struct ExactSampling {
    temperature: Option<f64>,
    top_p: Option<f64>,
}

impl Intercept for StableJsonBodyInterceptor {
    fn name(&self) -> &'static str {
        "AibpBedrockStableJsonBody"
    }

    fn modify_before_retry_loop(
        &self,
        context: &mut BeforeTransmitInterceptorContextMut<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let request = context.request_mut();
        let Some(body) = request
            .body()
            .bytes()
            .and_then(|b| stable_json_with(b, &self.sampling))
        else {
            return Ok(());
        };
        request
            .headers_mut()
            .insert("content-length", body.len().to_string());
        *request.body_mut() = aws_smithy_types::body::SdkBody::from(body);
        Ok(())
    }
}

/// `body` with every object's keys sorted, or `None` when it is not JSON.
/// Only keys are re-encoded; every scalar is copied as its original bytes, so
/// numbers keep their exact digits and large inline media strings are never
/// materialized.
#[cfg(test)]
fn stable_json(body: &[u8]) -> Option<Vec<u8>> {
    stable_json_with(body, &ExactSampling::default())
}

/// [`stable_json`], with `inferenceConfig.temperature` / `topP` written
/// from `sampling` where it holds a value.
fn stable_json_with(body: &[u8], sampling: &ExactSampling) -> Option<Vec<u8>> {
    let root: &RawValue = serde_json::from_slice(body).ok()?;
    let mut out = Vec::with_capacity(body.len());
    write_sorted(root, &mut out, Slot::Root(sampling)).ok()?;
    Some(out)
}

/// Where in the body [`write_sorted`] is, as far as the exact sampling
/// values care.
#[derive(Clone, Copy)]
enum Slot<'a> {
    Root(&'a ExactSampling),
    InferenceConfig(&'a ExactSampling),
    Other,
}

fn write_sorted(value: &RawValue, out: &mut Vec<u8>, slot: Slot<'_>) -> serde_json::Result<()> {
    let raw = value.get();
    match raw.as_bytes().first() {
        Some(b'{') => {
            let map: std::collections::BTreeMap<String, &RawValue> = serde_json::from_str(raw)?;
            out.push(b'{');
            for (i, (k, v)) in map.into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                serde_json::to_writer(&mut *out, &k)?;
                out.push(b':');
                let exact = match (slot, k.as_str()) {
                    (Slot::InferenceConfig(s), "temperature") => s.temperature,
                    (Slot::InferenceConfig(s), "topP") => s.top_p,
                    _ => None,
                };
                if let Some(exact) = exact {
                    serde_json::to_writer(&mut *out, &exact)?;
                    continue;
                }
                let inner = match (slot, k.as_str()) {
                    (Slot::Root(s), "inferenceConfig") => Slot::InferenceConfig(s),
                    _ => Slot::Other,
                };
                write_sorted(v, out, inner)?;
            }
            out.push(b'}');
        }
        Some(b'[') => {
            let items: Vec<&RawValue> = serde_json::from_str(raw)?;
            out.push(b'[');
            for (i, v) in items.into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_sorted(v, out, Slot::Other)?;
            }
            out.push(b']');
        }
        _ => out.extend_from_slice(raw.as_bytes()),
    }
    Ok(())
}

/// Hands each response head to [`aibp_gateway::note_upstream_response`],
/// which the SDK's typed outputs would otherwise hide.
#[derive(Debug)]
struct ResponseHeadersInterceptor;

impl Intercept for ResponseHeadersInterceptor {
    fn name(&self) -> &'static str {
        "AibpBedrockResponseHeaders"
    }

    fn read_before_deserialization(
        &self,
        context: &BeforeDeserializationInterceptorContextRef<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let mut headers = http::HeaderMap::new();
        for (name, value) in context.response().headers() {
            if let (Ok(name), Ok(value)) = (
                http::HeaderName::from_bytes(name.as_bytes()),
                http::HeaderValue::from_str(value),
            ) {
                headers.append(name, value);
            }
        }
        aibp_gateway::note_upstream_response(&headers);
        Ok(())
    }
}

/// Pull the upstream model id off the BridgeContext.
pub(crate) fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .model_name
        .as_deref()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
}

/// **Audit M2** — defense-in-depth check on the upstream model id
/// before it's URL-encoded into the Bedrock `/model/<id>/invoke`
/// path. The SDK encodes reserved characters, but pinning the
/// allowed set at the gateway layer prevents log-injection /
/// dashboard-label corruption (the model id propagates into metrics
/// labels) and forces typos to fail loudly at registration time.
///
/// Bedrock model ids are documented as
/// `<publisher>.<family>-<version>:<revision>` with all-ASCII tokens.
pub(crate) fn validate_model_id_chars(model_id: &str) -> Result<(), BridgeError> {
    if !model_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':' | '_' | '/'))
    {
        return Err(BridgeError::InvalidUpstreamConfig(format!(
            "bedrock model id {model_id:?} contains unexpected characters — \
             only [A-Za-z0-9._:/-] are allowed"
        )));
    }
    Ok(())
}

#[async_trait]
impl Bridge for BedrockBridge {
    fn name(&self) -> &'static str {
        self.name
    }

    fn wire_protocol(&self) -> &'static str {
        aibp_core::Adapter::Bedrock.wire_protocol()
    }

    fn reads_cache_markers(&self, ctx: &BridgeContext) -> bool {
        upstream_model(ctx).is_ok_and(|id| {
            !matches!(
                CachePoints::for_publisher(BedrockPublisher::from_model_id(id)),
                CachePoints::Off
            )
        })
    }

    async fn chat(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        self.chat_cow(std::borrow::Cow::Borrowed(req), ctx).await
    }

    fn serves_anthropic_messages(&self, upstream_model: &str) -> bool {
        crate::native::serves_anthropic_messages(upstream_model)
    }

    async fn anthropic_messages(
        &self,
        body: serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<aibp_gateway::NativeMessages, BridgeError> {
        self.native_messages(body, ctx).await
    }

    async fn anthropic_count_tokens(
        &self,
        body: serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<serde_json::Value, BridgeError> {
        self.native_count_tokens(body, ctx).await
    }

    async fn chat_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        let req = aibp_gateway::tool_calls::chat_without_thought_signatures(req);
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        let publisher = resolve_publisher(upstream_id)?;
        if crate::openai_compat::serves(&req, upstream_id) {
            let endpoint = self.chat_completions_endpoint(ctx)?;
            return crate::openai_compat::chat(endpoint, req, ctx, upstream_id).await;
        }
        // InvokeModel and Converse take tools, not the legacy fields.
        let (req, legacy) = aibp_gateway::tool_calls::legacy_functions_as_tools(req)?;
        // Claude answers a non-streamed request through InvokeModel, in
        // Anthropic Messages shape; every other publisher, and every
        // streamed request, through Converse.
        // InvokeModel has no place for `requestMetadata`, a Bedrock
        // `outputConfig`, `additionalModelResponseFieldPaths` or
        // `promptVariables`, so a Claude request carrying one is served by
        // Converse, as it is when streamed.
        let needs_converse = [
            "requestMetadata",
            "outputConfig",
            "additionalModelResponseFieldPaths",
            "promptVariables",
        ]
        .iter()
        .any(|k| req.extra.get(*k).is_some_and(|v| !v.is_null()));
        match publisher {
            Some(BedrockPublisher::Anthropic) if !needs_converse => {
                self.chat_anthropic(req, ctx, upstream_id).await
            }
            _ => self.chat_converse(req, ctx, upstream_id).await,
        }
        .map(|resp| legacy.reply(resp))
    }

    async fn chat_stream(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        self.chat_stream_cow(std::borrow::Cow::Borrowed(req), ctx)
            .await
    }

    async fn chat_stream_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        let req = aibp_gateway::tool_calls::chat_without_thought_signatures(req);
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        resolve_publisher(upstream_id)?;
        if crate::openai_compat::serves(&req, upstream_id) {
            let endpoint = self.chat_completions_endpoint(ctx)?;
            return crate::openai_compat::chat_stream(endpoint, req, ctx, upstream_id).await;
        }
        // InvokeModel and Converse take tools, not the legacy fields.
        let (req, legacy) = aibp_gateway::tool_calls::legacy_functions_as_tools(req)?;
        // The tool route's JSON only exists once the synthetic tool call
        // has been assembled, so it cannot be streamed as it arrives.
        // Run the request non-streaming — through `chat`, so each
        // publisher keeps the wire it answers on — and fake-stream the
        // translated result: the client sees an ordinary chunk sequence,
        // and usage rides its own terminal chunk exactly as on a real
        // stream.
        if matches!(
            bedrock_structured_output(&req, upstream_id),
            StructuredOutput::Tool(_)
        ) {
            // The leg is not streaming, so it runs under the budget a
            // non-streaming call would have got — the streaming budget
            // this context carries bounds a chunk gap, not a completion.
            let chunks = response_into_fake_stream_chunks(
                self.chat_cow(req, &ctx.non_streaming_ctx()).await?,
            );
            return Ok(legacy.reply_stream(Box::pin(async_stream::stream! {
                for chunk in chunks {
                    yield Ok(chunk);
                }
            })));
        }
        self.chat_converse_stream(req, ctx, upstream_id)
            .await
            .map(|stream| legacy.reply_stream(stream))
    }

    /// Native Bedrock embeddings (#723), LiteLLM `litellm/llms/bedrock/embed/`
    /// parity: `amazon.titan-embed-*` (Titan G1/V2 — the model embeds ONE
    /// text per InvokeModel, so batch inputs loop; LiteLLM iterates the
    /// same way) and `cohere.embed-*` (whole batch in one call). Other
    /// publishers expose no embedding models on Bedrock.
    async fn embed(
        &self,
        req: &EmbeddingRequest,
        ctx: &BridgeContext,
    ) -> Result<EmbeddingResponse, BridgeError> {
        req.require_text_input()?;
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        let client = self.build_client_from_ctx(ctx).await?;
        let started = Instant::now();
        let deadline = ctx.deadline;

        let mut data = Vec::with_capacity(req.input.len());
        let mut prompt_tokens: u64 = 0;
        let mut usage_reported = false;

        let base_id = strip_region_prefix(upstream_id);
        if base_id.starts_with("amazon.titan-embed") {
            usage_reported = !req.input.is_empty();
            for (i, text) in req.input.iter().enumerate() {
                let mut body = serde_json::json!({"inputText": text});
                // Text V2 takes `dimensions`, Multimodal G1 takes
                // `embeddingConfig.outputEmbeddingLength`, and Text G1 has
                // no vector length (and rejects unknown keys).
                if let Some(dims) = req.dimensions {
                    if base_id.starts_with("amazon.titan-embed-image") {
                        body["embeddingConfig"] =
                            serde_json::json!({"outputEmbeddingLength": dims});
                    } else if base_id.contains("v2") {
                        body["dimensions"] = dims.into();
                    }
                }
                let body_bytes = serde_json::to_vec(&body)
                    .map_err(|e| BridgeError::Config(format!("serialize Titan embed body: {e}")))?;
                let resp = client
                    .invoke_model()
                    .model_id(upstream_id)
                    .content_type("application/json")
                    .accept("application/json")
                    .body(Blob::new(body_bytes))
                    .send()
                    .await
                    .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
                let parsed: TitanEmbedResponse = serde_json::from_slice(resp.body().as_ref())
                    .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
                if let Some(token_count) = parsed.input_text_token_count {
                    prompt_tokens += token_count;
                } else {
                    usage_reported = false;
                }
                data.push(EmbeddingObject {
                    index: i as u32,
                    object: "embedding".to_string(),
                    embedding: EmbeddingVector::Float(parsed.embedding),
                });
            }
        } else if base_id.starts_with("cohere.embed") {
            // Borrows the texts rather than copying them into a `Value`:
            // the body is what the SDK holds for the whole upstream wait.
            #[derive(serde::Serialize)]
            struct CohereEmbedRequest<'a> {
                texts: &'a [String],
                input_type: &'a str,
                #[serde(skip_serializing_if = "Option::is_none")]
                embedding_types: Option<serde_json::Value>,
                #[serde(skip_serializing_if = "Option::is_none")]
                output_dimension: Option<u32>,
            }
            // `encoding_format` names the embedding type when the caller
            // gave no `embedding_types`; base64 is served from floats.
            let embedding_types = req.embedding_types.clone().or_else(|| {
                req.encoding_format.as_deref().map(|f| {
                    let f = if f == "base64" { "float" } else { f };
                    serde_json::json!([f])
                })
            });
            let body_bytes = Vec::from(
                aibp_gateway::json_body(&CohereEmbedRequest {
                    texts: &req.input,
                    // The caller's purpose; `search_document` when it gave none.
                    input_type: req.input_type.as_deref().unwrap_or("search_document"),
                    embedding_types,
                    // Embed v4 takes a vector length; v3 has a fixed one.
                    output_dimension: req.dimensions.filter(|_| base_id.contains("embed-v4")),
                })
                .map_err(|e| BridgeError::Config(format!("serialize Cohere embed body: {e}")))?,
            );
            let resp = client
                .invoke_model()
                .model_id(upstream_id)
                .content_type("application/json")
                .accept("application/json")
                .body(Blob::new(body_bytes))
                .send()
                .await
                .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
            let parsed: CohereEmbedResponse = serde_json::from_slice(resp.body().as_ref())
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
            for (i, values) in parsed.embeddings.into_vectors().into_iter().enumerate() {
                data.push(EmbeddingObject {
                    index: i as u32,
                    object: "embedding".to_string(),
                    embedding: EmbeddingVector::Float(values),
                });
            }
            // Cohere reports billed tokens under `meta.billed_units` when it
            // reports any; without them the count is unavailable, never a
            // zero presented as reported.
            if let Some(tokens) = parsed
                .meta
                .and_then(|m| m.billed_units)
                .and_then(|b| b.input_tokens)
            {
                prompt_tokens = tokens;
                usage_reported = true;
            }
        } else {
            return Err(BridgeError::Config(format!(
                "bedrock embeddings support amazon.titan-embed-* and cohere.embed-* \
                 model ids; got {upstream_id:?}"
            )));
        }

        let tokens = prompt_tokens.min(u32::MAX as u64) as u32;
        let source = if usage_reported {
            EmbeddingUsageSource::Reported
        } else {
            EmbeddingUsageSource::Unavailable
        };
        Ok(EmbeddingResponse {
            object: "list".to_string(),
            model: req.model.clone(),
            data,
            usage: EmbeddingUsage {
                prompt_tokens: tokens,
                total_tokens: tokens,
                // The upstream reports no total; the one above is the prompt
                // count, filled for the client.
                upstream_total_tokens: 0,
                source,
            },
        })
    }
}

/// Titan embed response per the Amazon Titan Embeddings docs
/// (`embedding` + `inputTextTokenCount`).
#[derive(Debug, Deserialize)]
struct TitanEmbedResponse {
    embedding: Vec<f32>,
    #[serde(rename = "inputTextTokenCount")]
    input_text_token_count: Option<u64>,
}

/// Cohere-on-Bedrock embed response: `embeddings` is one vector per text
/// (`embeddings_floats`), or an object keyed by embedding type
/// (`embeddings_by_type`, the Embed v4 shape when types are requested).
#[derive(Debug, Deserialize)]
struct CohereEmbedResponse {
    embeddings: CohereEmbeddings,
    #[serde(default)]
    meta: Option<CohereMeta>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CohereEmbeddings {
    Floats(Vec<Vec<f32>>),
    ByType(std::collections::BTreeMap<String, Vec<Vec<f32>>>),
}

impl CohereEmbeddings {
    /// The vectors of the response, `float` first when several types came
    /// back.
    fn into_vectors(self) -> Vec<Vec<f32>> {
        match self {
            Self::Floats(v) => v,
            Self::ByType(mut by_type) => by_type
                .remove("float")
                .or_else(|| by_type.into_values().next())
                .unwrap_or_default(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct CohereMeta {
    #[serde(default)]
    billed_units: Option<CohereBilledUnits>,
}

#[derive(Debug, Deserialize)]
struct CohereBilledUnits {
    #[serde(default)]
    input_tokens: Option<u64>,
}

/// Fit the Anthropic Messages body InvokeModel sends to what Bedrock's
/// Claude takes: the Bedrock-native blocks come off the body (they travel
/// as request headers), and the caller's `additionalModelRequestFields`
/// join it, as Converse does for Claude. `stop`, `stop_sequences` and
/// `max_completion_tokens` are not touched here: the body keeps what the
/// shared Anthropic builder (and any body override) put there, so a value
/// the builder cannot map reaches the upstream as sent.
fn shape_invoke_body(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    req: &ChatFormat,
    header_betas: Vec<String>,
) {
    for key in [
        "guardrailConfig",
        "performanceConfig",
        "serviceTier",
        "service_tier",
        "requestMetadata",
        "outputConfig",
        "additionalModelRequestFields",
    ] {
        obj.remove(key);
    }
    if let Some(serde_json::Value::Object(fields)) = req.extra.get("additionalModelRequestFields") {
        for (k, v) in fields {
            obj.insert(k.clone(), v.clone());
        }
    }
    aibp_provider_anthropic::platform::retain_bedrock_thinking_display(obj);
    fold_betas(obj, header_betas);
    aibp_provider_anthropic::platform::retain_bedrock_betas(obj);
}

impl BedrockBridge {
    /// Dispatch Anthropic-on-Bedrock chat via the legacy /invoke
    /// path. Body shape per
    /// <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages.html>:
    /// the Anthropic Messages JSON minus the `model` field (Bedrock
    /// keys dispatch off the URL) plus `anthropic_version:
    /// "bedrock-2023-05-31"`. Kept alongside `chat_converse` because
    /// the existing customer deployments + e2e tests pin the
    /// Anthropic-shape outbound body; future PR can fold this into
    /// the Converse path once cp-api / dashboard tests have been
    /// updated to assert the Converse envelope instead.
    async fn chat_anthropic(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatResponse, BridgeError> {
        let client = self.build_client_from_ctx(ctx).await?;

        // The Anthropic request builder reads the Claude family version
        // off the model name to pick a structured-output shape, and
        // `anthropic.claude-…` is not a name it can read. Hand it the
        // Claude name the Bedrock id carries; the `model` field it lands
        // in is stripped below, since /invoke keys the model off the URL.
        // The Anthropic builder sizes a thinking budget against
        // `max_tokens`, so the caller's cap has to be there under either
        // name before it runs.
        let mut req = req;
        if req.max_tokens.is_none() {
            if let Some(cap) = crate::converse_req::max_tokens(&req) {
                req.to_mut().max_tokens = Some(cap);
            }
        }
        let anthropic_model = bedrock_claude_model_name(upstream_id).unwrap_or(upstream_id);
        let synthetic_json_tool = matches!(
            structured_output_for(&req, anthropic_model),
            StructuredOutput::Tool(_)
        );
        // Every intermediate stays inside this block, so only the wire
        // bytes are alive while the upstream is awaited.
        let urls = MediaUrls::Refused("Claude on Amazon Bedrock");
        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, |m| {
            anthropic_needs_fetch(m, urls)
        })
        .await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let body_bytes = {
            let (system, messages) = split_system_with(&req, urls, &fetched)
                .map_err(|e| BridgeError::InvalidRequest(format!("{e}")))?;
            let mut anthropic_req = build_request(&req, anthropic_model, system, messages, false)?;
            apply_auto_prompt_caching(&mut anthropic_req, &ctx.model);
            let mut body_value = serde_json::to_value(&anthropic_req).map_err(|e| {
                BridgeError::Config(format!("serialize Anthropic request body: {e}"))
            })?;
            drop(anthropic_req);
            // Bedrock takes a marker's `type` and `ttl` and nothing else.
            retain_cache_control_fields(&mut body_value, |k| matches!(k, "type" | "ttl"));
            // Apply the per-ProviderKey body override pipeline (#340) BEFORE the
            // Vertex-style Bedrock shaping below, so the `model`/`stream` strip
            // keeps the final say and an override can never reintroduce a
            // URL-borne `model` into the /invoke body.
            apply_body_overrides(&mut body_value, ctx);
            if let Some(obj) = body_value.as_object_mut() {
                shape_invoke_body(obj, &req, header_betas(ctx));
                obj.remove("model");
                obj.remove("stream");
                obj.insert(
                    "anthropic_version".to_string(),
                    serde_json::Value::String(BEDROCK_ANTHROPIC_VERSION.to_string()),
                );
            }
            Vec::from(aibp_gateway::json_body(&body_value).map_err(|e| {
                BridgeError::Config(format!("serialize Anthropic request body bytes: {e}"))
            })?)
        };

        let native = crate::converse_req::NativeBlocks::from_request(&req)?;
        // The owned request is not needed past its wire bytes.
        drop(req);
        let started = Instant::now();
        let deadline = ctx.deadline;
        let mut call = client
            .invoke_model()
            .model_id(upstream_id)
            .content_type("application/json")
            .accept("application/json")
            .body(Blob::new(body_bytes));
        // InvokeModel takes the Bedrock-native blocks as request headers.
        if let Some(g) = native.guardrail.as_ref() {
            let field = |k: &str| g.get(k).and_then(|v| v.as_str()).map(str::to_string);
            call = call
                .set_guardrail_identifier(field("guardrailIdentifier"))
                .set_guardrail_version(field("guardrailVersion"));
            if let Some(trace) = field("trace") {
                call = call.trace(aws_sdk_bedrockruntime::types::Trace::from(
                    trace.to_ascii_uppercase().as_str(),
                ));
            }
        }
        if let Some(p) = native.performance.as_ref() {
            call = call.performance_config_latency(p.latency().clone());
        }
        if let Some(tier) = native.service_tier.as_ref() {
            call = call.service_tier(tier.r#type().clone());
        }
        let resp = call
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
        let request_id = aws_sdk_bedrockruntime::operation::RequestId::request_id(&resp)
            .unwrap_or_default()
            .to_string();

        let parsed: AnthropicResponse = serde_json::from_slice(resp.body().as_ref())
            .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
        let mut chat = response_into_chat_response(parsed);
        if chat.id.is_empty() {
            chat.id = request_id;
        }
        if synthetic_json_tool {
            unwrap_json_tool_call(&mut chat);
        }
        Ok(chat)
    }

    /// The Chat Completions endpoint for this provider key: its parsed
    /// credentials, its `api_base` (or the region's host), and the extra
    /// headers the SigV4 signature covers.
    fn chat_completions_endpoint(
        &self,
        ctx: &BridgeContext,
    ) -> Result<crate::openai_compat::Endpoint, BridgeError> {
        let creds = BedrockSecret::parse(&ctx.provider_key.api_key)?;
        #[cfg(test)]
        let base = self
            .endpoint_url_override
            .clone()
            .or_else(|| ctx.provider_key.api_base.clone());
        #[cfg(not(test))]
        let base = ctx.provider_key.api_base.clone();
        Ok(crate::openai_compat::Endpoint {
            client: aibp_gateway::upstream_tls::client_for_provider_key(
                &self.http,
                ctx.provider_key.upstream_connection().as_ref(),
            ),
            creds,
            base,
            extra_headers: filtered_extra_headers(&ctx.header_ctx(), false),
        })
    }

    /// Resolve credentials + build an SDK client. Pulled out of
    /// `chat_converse` / `chat_converse_stream` because both methods
    /// need it and the body is identical.
    pub(crate) async fn build_client_from_ctx(
        &self,
        ctx: &BridgeContext,
    ) -> Result<BedrockClient, BridgeError> {
        // Parse credentials per-request to keep the bridge stateless —
        // credential rotation lands as soon as the PK snapshot
        // refreshes, no client cache invalidation needed.
        let creds = BedrockSecret::parse(&ctx.provider_key.api_key)?;
        let endpoint_url = {
            #[cfg(test)]
            {
                self.endpoint_url_override
                    .as_deref()
                    .or(ctx.provider_key.api_base.as_deref())
            }
            #[cfg(not(test))]
            {
                ctx.provider_key.api_base.as_deref()
            }
        };
        // Converse paths carry no JSON body, but default_headers still apply
        // (header-level, publisher-agnostic) via the signing interceptor.
        let auth = creds.request_auth(ctx.deadline).await?;
        let claude = upstream_model(ctx).is_ok_and(|id| {
            BedrockPublisher::from_model_id(id) == Some(BedrockPublisher::Anthropic)
        });
        build_client(
            &auth,
            creds.region(),
            endpoint_url,
            &ctx.header_ctx(),
            claude,
            ctx.deadline,
        )
    }

    /// Dispatch Bedrock chat via the unified Converse API.
    ///
    /// Request: `POST /model/<modelId>/converse`. The SDK builds the
    /// Converse JSON envelope from typed builders, signs SigV4, and POSTs
    /// to the resolved endpoint. Converse uses ONE wire shape for every
    /// Bedrock publisher.
    ///
    /// Reference: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html>
    async fn chat_converse(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatResponse, BridgeError> {
        let client = self.build_client_from_ctx(ctx).await?;
        let fetched =
            fetch_media_urls_including_tool_results(&req, ctx, Encoding::Bytes, |_| true).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let publisher = BedrockPublisher::from_model_id(upstream_id);
        let native = crate::converse_req::NativeBlocks::from_request(&req)?;
        // A caller's `response_format` becomes one of two request shapes
        // here, picked by whether the model constrains its own decoding.
        let structured = bedrock_structured_output(&req, upstream_id);
        let json_tool_schema = match &structured {
            StructuredOutput::Tool(schema) => Some(schema),
            _ => None,
        };
        let tool_config = build_tool_config(&req, json_tool_schema, publisher, upstream_id)?;
        let parts = ConverseParts::build(
            &req,
            upstream_id,
            &fetched,
            tool_config.as_ref(),
            native.guardrail.is_some(),
            ctx,
        )?;

        let started = Instant::now();
        let deadline = ctx.deadline;
        let interceptor = StableJsonBodyInterceptor {
            sampling: parts.sampling,
        };
        let mut call = client.converse().model_id(upstream_id);
        for sb in parts.systems {
            call = call.system(sb);
        }
        for mb in parts.messages {
            call = call.messages(mb);
        }
        if let Some(cfg) = parts.inference {
            call = call.inference_config(cfg);
        }
        if let Some(fields) = parts.additional {
            call = call.additional_model_request_fields(fields);
        }
        let output_config = match &structured {
            StructuredOutput::Native(schema) => build_output_config(&req, schema),
            _ => None,
        };
        if let Some(cfg) = output_config.or(native.output_config.clone()) {
            call = call.output_config(cfg);
        }
        if let Some(tc) = tool_config {
            call = call.tool_config(tc);
        }
        if let Some(g) = native.converse_guardrail() {
            call = call.guardrail_config(g);
        }
        if let Some(p) = native.performance {
            call = call.performance_config(p);
        }
        if let Some(t) = native.service_tier {
            call = call.service_tier(t);
        }
        for (k, v) in native.request_metadata {
            call = call.request_metadata(k, v);
        }
        for (k, v) in native.prompt_variables {
            call = call.prompt_variables(k, v);
        }
        call = call.set_additional_model_response_field_paths(native.response_field_paths);

        // The owned request is not needed past its wire bytes.
        drop(req);
        let resp = call
            .customize()
            .interceptor(interceptor)
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
        let request_id = aws_sdk_bedrockruntime::operation::RequestId::request_id(&resp)
            .unwrap_or_default()
            .to_string();
        let mut chat = converse_output_into_chat_response(resp, upstream_id);
        chat.id = request_id;
        if json_tool_schema.is_some() {
            unwrap_json_tool_call(&mut chat);
        }
        Ok(chat)
    }

    /// Dispatch Bedrock chat via the unified Converse stream API.
    ///
    /// Request: `POST /model/<modelId>/converse-stream`. The SDK
    /// reads the binary `vnd.amazon.eventstream` body internally and
    /// yields typed [`ConverseStreamOutput`] events through the
    /// returned stream; each maps to zero, one, or two [`ChatChunk`]s —
    /// see [`emit_converse_chunk`].
    ///
    /// Reference: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html>
    async fn chat_converse_stream(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        upstream_id: &str,
    ) -> Result<ChatChunkStream, BridgeError> {
        let client = self.build_client_from_ctx(ctx).await?;
        let fetched =
            fetch_media_urls_including_tool_results(&req, ctx, Encoding::Bytes, |_| true).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let publisher = BedrockPublisher::from_model_id(upstream_id);
        let native = crate::converse_req::NativeBlocks::from_request(&req)?;
        // Only the native structured-output shape reaches this path —
        // `chat_stream` diverts the tool route before it gets here,
        // because a tool call cannot be streamed before it is complete.
        let tool_config = build_tool_config(&req, None, publisher, upstream_id)?;
        let parts = ConverseParts::build(
            &req,
            upstream_id,
            &fetched,
            tool_config.as_ref(),
            native.guardrail.is_some(),
            ctx,
        )?;

        let started = Instant::now();
        let deadline = ctx.deadline;
        let interceptor = StableJsonBodyInterceptor {
            sampling: parts.sampling,
        };
        let mut call = client.converse_stream().model_id(upstream_id);
        for sb in parts.systems {
            call = call.system(sb);
