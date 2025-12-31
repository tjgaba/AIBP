//! kind=bedrock guardrail dispatcher — calls AWS Bedrock's
//! `ApplyGuardrail` API on every chat request and translates the
//! response into a [`GuardrailVerdict`].
//!
//! PRD-09c §6 Phase 2. The cp-api side ships the
//! envelope-encrypted secret; cp-api decrypts at projection time
//! so this module only handles plaintext credentials. We never log
//! the secret.
//!
//! Behavior matrix (failure modes). The effective `fail_open` is the
//! outer `Guardrail::fail_open` on the INPUT hook and the independent
//! `BedrockConfig::output_fail_open` (default fail-closed) on the OUTPUT
//! hook, so a Bedrock outage can't release unscanned model output by
//! default:
//!
//! | Bedrock response                | `fail_open` | Verdict                        |
//! |---------------------------------|-------------|--------------------------------|
//! | `action=NONE`                   | n/a         | Allow                          |
//! | intervened, hard block          | n/a         | Block { reason }               |
//! | intervened, ANONYMIZED only     | n/a         | masked write-back on the segment path (`moderate_*_segments`); Block on the blob path (`check_*`, no write-back channel) |
//! | 5xx / IO error                  | true        | Bypass { "bedrock_5xx" }       |
//! | 5xx / IO error                  | false       | Block { "bedrock unavailable" } |
//! | timeout (`latency_mode=timed`)  | true        | Bypass { "bedrock_timeout" }   |
//! | timeout (`latency_mode=timed`)  | false       | Block { "bedrock timeout" }    |
//! | throttle (ThrottlingException or 429) | true  | Bypass { "bedrock_throttled" } |
//! | throttle                        | false       | Block { "bedrock throttled" }  |
//! | other 4xx, or credentials refused before signing | true | Bypass { "bedrock_config_error" } |
//! | other 4xx, or credentials refused before signing | false | Block { "bedrock unavailable" } |
//! | payload refused for its size    | n/a         | re-sent in pieces; only a refusal that cannot be made smaller surfaces, as Bypass { "bedrock_too_large" } / Block |
//!
//! `latency_mode=serial` waits unconditionally — the timeout row
//! never fires.

use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{
    BedrockAWSCredentials, BedrockConfig, BedrockLatencyMode, GuardrailHookPoint,
};
use aibp_gateway::aws_auth::{AssumeRole, AwsAuth, AwsAuthMode, AwsAuthSpec};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;
use aws_sdk_bedrockruntime::config::timeout::TimeoutConfig;
use aws_sdk_bedrockruntime::config::{BehaviorVersion, Region};
use aws_sdk_bedrockruntime::operation::apply_guardrail::{
    ApplyGuardrailError, ApplyGuardrailOutput,
};
use aws_sdk_bedrockruntime::types::{
    GuardrailAction, GuardrailAssessment, GuardrailContentBlock, GuardrailContentSource,
    GuardrailSensitiveInformationPolicyAction, GuardrailTextBlock,
};
use aws_sdk_bedrockruntime::Client;
use aws_smithy_runtime_api::client::result::SdkError;
use aws_smithy_runtime_api::http::Response;

use crate::{Guardrail, GuardrailVerdict, SegmentsOutcome};

/// Batch size, in characters, used to re-send content AWS has already
/// refused as too large.
///
/// Not a limit: AWS's real per-request ceiling is a service quota that
/// varies by region, by policy type, by tier, and is adjustable per
/// account (25–1 000 text units of 1 000 characters each), so it cannot
/// be known here — see `crate::too_large`. Requests AWS accepts are
/// always sent whole, in a single call, and this value only takes effect
/// after a refusal. 25 000 is the smallest ceiling any region publishes
/// (25 text units), so a batch built to it is one AWS will take
/// everywhere; a batch that is somehow still refused is split again, so
/// the value trades round trips against batch size and cannot fail a
/// request on its own.
const BEDROCK_REFUSAL_BATCH_CHARS: usize = 25_000;

/// One Bedrock guardrail row, materialised into a request-time
/// dispatcher. Built once per snapshot from
/// [`aibp_core::models::Guardrail`] + plaintext credentials.
pub struct BedrockGuardrail {
    /// Operator-facing row name. Kept for log labels; the trait's
    /// static `name()` returns "bedrock" so the metric cardinality
    /// stays bounded.
    pub row_name: String,
    pub guardrail_id: String,
    pub guardrail_version: String,
    pub hook_point: GuardrailHookPoint,
    pub latency_mode: BedrockLatencyMode,
    /// Fail-open policy for the INPUT hook (the outer `Guardrail::fail_open`).
    pub fail_open: bool,
    /// Fail-open policy for the OUTPUT hook (`BedrockConfig::output_fail_open`,
    /// default fail-closed). Kept separate so a Bedrock outage can't release
    /// unscanned model output by default.
    pub output_fail_open: bool,
    /// AWS SDK client, pre-configured with the row's region and
    /// static credentials. Wrapped in `Arc` so swapping snapshots
    /// doesn't drop a client mid-request.
    client: Arc<Client>,
}

/// The HTTP stack this guardrail's SDK client is built on.
///
/// One pool for the process is right for the gateway, which runs a
/// single tokio runtime for as long as it lives, and wrong for this
/// crate's test binary, where each `#[tokio::test]` owns a runtime and
/// drops it while the process-wide pool keeps the connections spawned
/// on it — a later test handed one gets hyper's `DispatchGone` instead
/// of the upstream's answer. Under test, one pool per client. Same
/// reasoning, same shape, as the Bedrock provider bridge.
#[cfg(not(test))]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aibp_gateway::upstream_tls::aws_http_client()
}

#[cfg(test)]
fn sdk_http_client() -> aws_smithy_runtime_api::client::http::SharedHttpClient {
    aibp_gateway::upstream_tls::build_aws_http_client()
}

/// How a guardrail's `aws_credentials` authenticate, in its region.
/// AssumeRole options without a `role_arn` have no role to apply to and
/// are not used.
fn auth_spec(cfg: &BedrockConfig) -> AwsAuthSpec {
    let assume = |role_arn: &Option<String>,
                  external_id: &Option<String>,
                  role_session_name: &Option<String>| {
        role_arn.as_ref().map(|role_arn| AssumeRole {
            role_arn: role_arn.clone(),
            external_id: external_id.clone(),
            role_session_name: role_session_name.clone(),
        })
    };
    let (mode, assume_role) = match &cfg.aws_credentials {
        BedrockAWSCredentials::Static {
            access_key_id,
            secret_access_key,
            session_token,
            role_arn,
            external_id,
            role_session_name,
        } => (
            AwsAuthMode::AccessKey {
                access_key_id: access_key_id.clone(),
                secret_access_key: secret_access_key.clone(),
                session_token: session_token.clone(),
            },
            assume(role_arn, external_id, role_session_name),
        ),
        BedrockAWSCredentials::ApiKey { api_key } => (AwsAuthMode::ApiKey(api_key.clone()), None),
        BedrockAWSCredentials::DefaultChain {
            role_arn,
            external_id,
            role_session_name,
        } => (
            AwsAuthMode::DefaultChain,
            assume(role_arn, external_id, role_session_name),
        ),
    };
    AwsAuthSpec {
        mode,
        assume_role,
        region: cfg.region.clone(),
    }
}

impl BedrockGuardrail {
    /// Build the dispatcher from a parsed [`BedrockConfig`]. Caller
    /// owns the row's `name`, `hook_point`, and `fail_open` (they
    /// live on the outer Guardrail struct, not on the kind config),
    /// plus the optional deployment-wide `endpoint_url` override
    /// (sourced from `aibp_core::Config::bedrock_endpoint_url` —
    /// `None` means the SDK default, i.e. real AWS Bedrock).
    ///
    /// Empty-string overrides are treated as unset by the caller so
    /// a `docker run -e AIBP_BEDROCK_ENDPOINT_URL=` doesn't
    /// accidentally redirect; this constructor doesn't filter again.
    ///
    /// Synchronous on purpose: the snapshot rebuild path is sync (a
    /// blocking call from inside the etcd-watch supervisor's
    /// `arc_swap::store`), and `aws_config::defaults().load().await`
    /// is only async because of credential-source discovery (env,
    /// IMDS, file). Discovery is left to the credentials provider,
    /// which runs it on the first call and refreshes it after, so the
    /// `SdkConfig` is composed directly via the builder.
    pub fn new(
        row_name: impl Into<String>,
        cfg: &BedrockConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        endpoint_url: Option<String>,
    ) -> Self {
        let row_name = row_name.into();
        if let Some(url) = endpoint_url.as_ref() {
            // Visible at INFO so an operator inspecting DP logs sees
            // "Bedrock isn't talking to AWS" without having to grep
            // env. Prints once per BedrockGuardrail materialised from
            // the snapshot, which is rare (snapshot rebuild only).
            tracing::info!(
                guardrail_name = %row_name,
                endpoint = %url,
                bedrock_guardrail_id = %cfg.guardrail_id,
                "BedrockGuardrail using endpoint URL override (Config.bedrock_endpoint_url)",
            );
        }
        Self::with_endpoint(row_name, cfg, hook_point, fail_open, endpoint_url)
    }

    /// Internal constructor that accepts an optional `endpoint_url`
    /// override. Production calls `new()` with the value forwarded
    /// from `Config::bedrock_endpoint_url`; tests pass a wiremock
    /// URL to point the SDK at a local canned-response server.
    fn with_endpoint(
        row_name: impl Into<String>,
        cfg: &BedrockConfig,
        hook_point: GuardrailHookPoint,
        fail_open: bool,
        endpoint_url: Option<String>,
    ) -> Self {
        let auth = aibp_gateway::aws_auth::resolve(&auth_spec(cfg));
        // The dial budget the operator configured, exactly as the
        // provider bridge applies it. Without a `TimeoutConfig` the SDK's
        // default plugins substitute their own 3.1s and
        // `upstream.connect_timeout` never reaches this client at all.
        // `0` (disabled) has to be passed on explicitly, or those same
        // plugins put the 3.1s back.
        let mut timeouts = TimeoutConfig::builder();
        match aibp_gateway::upstream_http::config().connect_timeout {
            Some(d) => timeouts = timeouts.connect_timeout(d),
            None => timeouts = timeouts.disable_connect_timeout(),
        }
        let mut builder = aws_config::SdkConfig::builder()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new(cfg.region.clone()))
            .timeout_config(timeouts.build())
            // Same HTTP stack as the Bedrock provider bridge, so
            // `upstream.tls.ca_file` covers the guardrail call too and
            // pooled connections expire on `upstream.pool_idle_timeout`.
            .http_client(sdk_http_client())
            // The retry sleep_impl is needed for the SDK's built-in
            // retries; aws-config's default features set this when
            // the rt-tokio feature is on (see workspace Cargo.toml).
            .sleep_impl(aws_smithy_async::rt::sleep::SharedAsyncSleep::new(
                aws_smithy_async::rt::sleep::TokioSleep::new(),
            ));
        if let AwsAuth::SigV4(provider) = &auth {
            builder = builder.credentials_provider(provider.clone());
        }
        if let Some(url) = endpoint_url {
            builder = builder.endpoint_url(url);
        }
        let sdk_cfg = builder.build();
        let mut conf = aws_sdk_bedrockruntime::config::Builder::from(&sdk_cfg);
        if let AwsAuth::Bearer(token) = auth {
            conf = conf
                .bearer_token(aws_sdk_bedrockruntime::config::Token::new(token, None))
                .auth_scheme_preference([
                    aws_smithy_runtime_api::client::auth::http::HTTP_BEARER_AUTH_SCHEME_ID,
                ]);
        }
        let client = Client::from_conf(conf.build());
        Self {
            row_name: row_name.into(),
            guardrail_id: cfg.guardrail_id.clone(),
            guardrail_version: cfg.guardrail_version.clone(),
            hook_point,
            latency_mode: cfg.latency_mode.clone(),
            fail_open,
            output_fail_open: cfg.output_fail_open,
            client: Arc::new(client),
        }
    }

    /// Fail-open policy that governs `source`. The input hook follows the
    /// outer `fail_open`; the output hook follows `output_fail_open` (default
    /// fail-closed) so a Bedrock outage can't release unscanned model output.
    fn fail_open_for(&self, source: &GuardrailContentSource) -> bool {
        match source {
            GuardrailContentSource::Output => self.output_fail_open,
            _ => self.fail_open,
        }
    }

    /// One `ApplyGuardrail` call carrying `texts` as one content block
    /// each (positional — `outputs[i]` aligns with `texts[i]` when
    /// Bedrock anonymizes), wrapped with `latency_mode` enforcement.
    async fn send(
        &self,
        source: GuardrailContentSource,
        texts: &[String],
    ) -> Result<ApplyGuardrailOutput, BedrockFailure> {
        let mut req = self
            .client
            .apply_guardrail()
            .guardrail_identifier(&self.guardrail_id)
            .guardrail_version(&self.guardrail_version)
            .source(source);
        for text in texts {
            req = req.content(GuardrailContentBlock::Text(
                GuardrailTextBlock::builder()
                    .text(text)
                    .build()
                    .expect("GuardrailTextBlock requires text — set above"),
            ));
        }

        match self.latency_mode {
            BedrockLatencyMode::Serial => req.send().await.map_err(BedrockFailure::from_sdk),
            BedrockLatencyMode::Timed { timeout_ms } => {
                match tokio::time::timeout(Duration::from_millis(timeout_ms as u64), req.send())
                    .await
                {
                    Ok(Ok(resp)) => Ok(resp),
                    Ok(Err(e)) => Err(BedrockFailure::from_sdk(e)),
                    Err(_) => Err(BedrockFailure::Timeout),
                }
            }
        }
    }

    /// `send`, splitting the payload only if AWS refuses it as too large.
    ///
    /// The whole payload goes first, so a request AWS would have accepted
    /// still costs exactly one call. Packing into fixed batches up front
    /// instead would split conversations AWS was happy to take whole and
    /// multiply both billed text units and guardrail latency on traffic
    /// that never had a size problem — and no fixed budget could avoid
    /// that, because the real ceiling is account-specific and unknowable
    /// here (see [`BEDROCK_REFUSAL_BATCH_CHARS`]).
    ///
    /// Once a refusal proves the payload is over the ceiling, a
    /// multi-slot payload is re-sent as batches of whole slots. Batching
    /// by slot rather than bisecting is what keeps the mask write-back
    /// aligned: each batch's `outputs[]` lines up with the slots that
    /// batch carried, so concatenating the batches reproduces a vector
    /// aligned with `texts`. A single slot that is itself over the
    /// ceiling has no slots left to divide, so its own text is split and
    /// the pieces' replacements are joined back into that one slot.
    ///
    /// A real block on any piece returns immediately: callers must not
    /// lose that verdict by continuing with the rest.
    async fn apply_split(
        &self,
        source: GuardrailContentSource,
        texts: &[String],
    ) -> Result<SplitOutcome, BedrockFailure> {
        match self.send(source.clone(), texts).await {
            Ok(resp) => Ok(SplitOutcome::from_response(
                &resp,
                texts,
                &self.guardrail_id,
                &self.row_name,
            )),
            Err(BedrockFailure::TooLarge { detail }) => {
                let batches = batch_by_chars(texts, BEDROCK_REFUSAL_BATCH_CHARS);
                if batches.len() > 1 {
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        bedrock_guardrail_id = %self.guardrail_id,
                        slots = texts.len(),
                        batches = batches.len(),
                        budget = BEDROCK_REFUSAL_BATCH_CHARS,
                        detail = %detail,
                        "bedrock refused the payload as too large; re-sending in batches",
                    );
                    let mut combined = SplitOutcome::Allow {
                        masked: Vec::new(),
                        counts: Default::default(),
                    };
                    for batch in batches {
                        let part = Box::pin(self.apply_split(source.clone(), &batch)).await?;
                        combined = match combined.merge(part) {
                            Some(c) => c,
                            None => return Ok(SplitOutcome::Block),
                        };
                    }
                    return Ok(combined);
                }
                if texts.len() > 1 {
                    // Bin-packing made no progress: the account's real
                    // ceiling is below our batch budget, which we cannot
                    // know (see BEDROCK_REFUSAL_BATCH_CHARS). Halve the
                    // slot list instead. This is also what guarantees
                    // termination — a payload that packs back to itself
                    // keeps halving until one slot is left, and that slot
                    // is divided by its own text below.
                    let (left, right) = texts.split_at(texts.len() / 2);
                    tracing::warn!(
                        guardrail_name = %self.row_name,
                        bedrock_guardrail_id = %self.guardrail_id,
                        slots = texts.len(),
                        detail = %detail,
                        "bedrock refused a payload already inside the batch budget; \
                         halving the content blocks",
                    );
                    let a = Box::pin(self.apply_split(source.clone(), left)).await?;
                    let b = Box::pin(self.apply_split(source.clone(), right)).await?;
                    return Ok(a.merge(b).unwrap_or(SplitOutcome::Block));
                }
                // One slot, still too large: divide its own text.
                let [only] = texts else {
                    // Zero slots and a refusal: nothing to divide.
                    return Err(BedrockFailure::TooLarge { detail });
                };
                // Aim for the batch budget, but never for a target that
                // would leave the text in one piece: a slot already
                // inside the budget and still refused has to be halved,
                // for the same reason the slot list above does — the
                // real ceiling is lower than anything we can assume.
                let len = only.chars().count();
                if len < 2 {
                    return Err(BedrockFailure::TooLarge { detail });
                }
                let target = BEDROCK_REFUSAL_BATCH_CHARS.min(len.div_ceil(2));
                let pieces = crate::chunk::chunk_text(only, target);
                if pieces.len() < 2 {
                    return Err(BedrockFailure::TooLarge { detail });
                }
                tracing::warn!(
                    guardrail_name = %self.row_name,
                    bedrock_guardrail_id = %self.guardrail_id,
                    pieces = pieces.len(),
                    budget = BEDROCK_REFUSAL_BATCH_CHARS,
                    detail = %detail,
                    "bedrock refused a single content block as too large; splitting its text",
                );
                let mut rebuilt = String::with_capacity(only.len());
                let mut counts: std::collections::BTreeMap<String, u32> = Default::default();
                for piece in &pieces {
                    let part =
                        Box::pin(self.apply_split(source.clone(), std::slice::from_ref(piece)))
                            .await?;
                    match part {
                        SplitOutcome::Block => return Ok(SplitOutcome::Block),
                        SplitOutcome::Allow {
                            masked,
                            counts: more,
                        } => match masked.first() {
                            // A piece AWS rewrote contributes its
                            // replacement; one it left alone contributes
                            // its original text, so the slot is rebuilt
                            // whole either way.
                            Some(m) if m != piece => {
                                for (k, v) in more {
                                    *counts.entry(k).or_insert(0) += v;
                                }
                                rebuilt.push_str(m);
                            }
                            _ => rebuilt.push_str(piece),
                        },
                    }
                }
                Ok(SplitOutcome::Allow {
                    masked: vec![rebuilt],
                    counts,
                })
            }
            Err(other) => Err(other),
        }
    }

    /// Blob-mode `ApplyGuardrail`: one joined content block, verdict only.
    /// Serves `check_input`/`check_output` — the families with no mask
    /// write-back channel — so an ANONYMIZE disposition maps to Block
    /// there (releasing the un-masked content would defeat the operator's
    /// policy; the segment path is where masking is honored).
    async fn apply(&self, source: GuardrailContentSource, text: String) -> GuardrailVerdict {
        let fail_open = self.fail_open_for(&source);
        let texts = std::slice::from_ref(&text);
        match self.apply_split(source, texts).await {
            Ok(SplitOutcome::Block) => GuardrailVerdict::block(format!(
                "bedrock guardrail {} intervened",
                self.guardrail_id
            )),
            Ok(outcome) => {
                if outcome.rewrote(texts) {
                    // No write-back channel on this path — fail toward
                    // the policy, as before the split existed.
                    GuardrailVerdict::block(format!(
                        "bedrock guardrail {} anonymized content",
                        self.guardrail_id
                    ))
                } else {
                    GuardrailVerdict::Allow
                }
            }
            Err(failure) => self.handle_failure(failure, fail_open),
        }
    }

    /// Segment-mode `ApplyGuardrail`: one content block per text slot,
    /// verdict + positional mask write-back. On an ANONYMIZE disposition
    /// Bedrock returns one `outputs[]` entry per input block; when that
    /// alignment holds the masked texts are returned for write-back.
    /// When it doesn't (a provider quirk we can't attribute to slots),
    /// keep the originals and continue — LiteLLM's `_merge_masked_texts`
    /// fallback: never misapply masked content to the wrong slot.
    async fn apply_segments(
        &self,
        source: GuardrailContentSource,
        texts: &[String],
    ) -> SegmentsOutcome {
        let fail_open = self.fail_open_for(&source);
        match self.apply_split(source, texts).await {
            Ok(SplitOutcome::Block) => SegmentsOutcome::from_verdict(GuardrailVerdict::block(
                format!("bedrock guardrail {} intervened", self.guardrail_id),
            )),
            Ok(outcome) => {
                if !outcome.rewrote(texts) {
                    return SegmentsOutcome::allow();
                }
                let SplitOutcome::Allow { masked, counts } = outcome else {
                    unreachable!("Block handled above")
                };
                SegmentsOutcome {
                    verdict: GuardrailVerdict::Allow,
                    masked: Some(masked),
                    counts,
                    monitor_hits: Vec::new(),
                }
            }
            Err(failure) => SegmentsOutcome::from_verdict(self.handle_failure(failure, fail_open)),
        }
    }

    fn handle_failure(&self, failure: BedrockFailure, fail_open: bool) -> GuardrailVerdict {
        let (reason, error_detail, error_source) = failure.log_fields();
        tracing::warn!(
            guardrail_name = %self.row_name,
            bedrock_guardrail_id = %self.guardrail_id,
            failure_tag = reason,
            error = error_detail,
            source = error_source,
            fail_open = fail_open,
            "bedrock ApplyGuardrail call failed",
        );
        if fail_open {
            GuardrailVerdict::Bypass {
                reason: reason.into(),
            }
        } else {
            GuardrailVerdict::block_unavailable(format!("bedrock unavailable ({reason})"), reason)
        }
    }
}

/// The result of one `apply_split` call, carrying enough to rebuild a
/// mask vector aligned with the slots it covered.
///
/// `Allow.masked[i]` is always present and always corresponds to slot
/// `i` — it holds AWS's replacement where one was returned and the
/// original text where it was not. Keeping unchanged slots in the vector
/// (rather than an `Option` per slot) is what lets batches concatenate:
/// merging two batches is appending their vectors, with no index
/// arithmetic to get wrong.
#[derive(Debug, PartialEq, Eq)]
enum SplitOutcome {
    Block,
    Allow {
        masked: Vec<String>,
        /// Entity-type counts AWS reported, summed across every call the
        /// split took. Names only — never matched values (#932).
        counts: std::collections::BTreeMap<String, u32>,
    },
}

impl SplitOutcome {
    fn from_response(
        resp: &ApplyGuardrailOutput,
        texts: &[String],
        guardrail_id: &str,
        row_name: &str,
    ) -> Self {
        match classify_response(resp, guardrail_id, row_name) {
            BedrockOutcome::Allow => Self::Allow {
                masked: texts.to_vec(),
                counts: Default::default(),
            },
            BedrockOutcome::Block => Self::Block,
            BedrockOutcome::Mask(outputs) => {
                if outputs.len() == texts.len() {
                    Self::Allow {
                        masked: outputs,
                        counts: anonymized_counts(resp),
                    }
                } else {
                    // Same fallback the un-split path takes: an
                    // unattributable rewrite is dropped rather than
                    // applied to the wrong slot.
                    tracing::warn!(
                        guardrail_name = %row_name,
                        bedrock_guardrail_id = %guardrail_id,
                        expected = texts.len(),
                        got = outputs.len(),
                        "bedrock masked outputs don't align with input \
                         blocks; skipping mask write-back",
                    );
                    Self::Allow {
                        masked: texts.to_vec(),
                        counts: Default::default(),
                    }
                }
            }
        }
    }

    /// Append `other`'s slots after this one's. `None` means the merge
    /// hit a block, which ends the whole scan.
    fn merge(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Block, _) | (_, Self::Block) => None,
            (
                Self::Allow {
                    mut masked,
                    mut counts,
                },
                Self::Allow {
                    masked: rest,
                    counts: more,
                },
            ) => {
                masked.extend(rest);
                for (k, v) in more {
                    *counts.entry(k).or_insert(0) += v;
                }
                Some(Self::Allow { masked, counts })
            }
        }
    }

    /// Whether any slot came back rewritten, i.e. whether the write-back
    /// is worth doing at all.
    fn rewrote(&self, texts: &[String]) -> bool {
        match self {
            Self::Block => false,
            Self::Allow { masked, .. } => masked.len() == texts.len() && masked != texts,
        }
    }
}

/// Group `texts` into batches whose combined length stays within
/// `budget` characters, keeping every slot whole and in order.
///
/// A slot longer than the budget on its own becomes its own batch — it
/// cannot be made smaller by grouping, and `apply_split` divides its
/// text instead.
fn batch_by_chars(texts: &[String], budget: usize) -> Vec<Vec<String>> {
    let mut batches: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut used = 0usize;
    for text in texts {
        let len = text.chars().count();
        if !current.is_empty() && used + len > budget {
            batches.push(std::mem::take(&mut current));
            used = 0;
        }
        used += len;
        current.push(text.clone());
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// The masking-aware interpretation of an `ApplyGuardrail` response.
///
/// Bedrock reports `action = GUARDRAIL_INTERVENED` for BOTH a hard block
