//! Build a runtime [`GuardrailChain`] from a typed snapshot of
//! `aibp_core::Guardrail` rows.
//!
//! Called by the DP every time the etcd watch supervisor swaps in a
//! new snapshot. The chain composes one runtime guardrail per
//! enabled domain row, in deterministic order so the operator's
//! `reason` strings stay stable across rebuilds.
//!
//! Disabled rows and rows whose `hook_point` excludes both lifecycle
//! sites are dropped here — they don't even allocate. Invalid regex
//! patterns are logged and skipped (the DP refuses to apply a rule
//! it can't compile, so a typo doesn't silently disarm the policy).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use aibp_core::models::{
    AibpSnapshot, AppliedGuardrail, Guardrail as DomainGuardrail, GuardrailAttachment,
    GuardrailHookPoint, GuardrailInputMessages, GuardrailKind, GuardrailMonitorHit,
    GuardrailScopeType, KeywordPattern,
};
use aibp_core::snapshot::ResourceTable;
use aibp_core::{ConfigStatus, IncomingRejection, SnapshotHandle};
use aibp_gateway::{ChatFormat, ChatResponse};
use async_trait::async_trait;

use crate::index::{GuardrailIndex, RequestContext, ScopeKind};
use crate::keyword::{KeywordBlocklist, KeywordRule};
use crate::pii::{builtin_rule, PiiAction, PiiGuardrail, PiiRule};
use crate::{
    Guardrail, GuardrailChain, GuardrailEmbedderSlot, GuardrailVerdict, Redaction, SegmentsOutcome,
    StreamOutputPolicy,
};

/// A snapshot table's guardrail entries in deterministic chain order:
/// `created_at` ascending (RFC3339 strings in a fixed offset compare
/// correctly lexicographically), rows without `created_at` after rows
/// that have it, ties broken by etcd id — so the order is always total.
///
/// `ResourceTable::entries()` is backed by a `DashMap`, whose iteration
/// order is arbitrary and varies run-to-run; building the chain straight
/// off it made "which Block fires first" random when multiple guardrails
/// match (#519 B.4a). The dashboard lists guardrails oldest-first, so the
/// chain evaluates oldest-first too. cp-api doesn't project `created_at`
/// yet — until it does, every row falls back to the id tiebreak, which is
/// still deterministic.
fn sorted_guardrail_entries(
    table: &ResourceTable<DomainGuardrail>,
) -> Vec<Arc<aibp_core::resource::ResourceEntry<DomainGuardrail>>> {
    let mut entries = table.entries();
    entries.sort_by(|a, b| {
        let ka = (
            a.value.created_at.is_none(),
            a.value.created_at.as_deref(),
            a.id.as_str(),
        );
        let kb = (
            b.value.created_at.is_none(),
            b.value.created_at.as_deref(),
            b.id.as_str(),
        );
        ka.cmp(&kb)
    });
    entries
}

/// Build a chain from a snapshot's `guardrails` table.
///
/// Rows are evaluated in deterministic `created_at`-ascending order (see
/// [`sorted_guardrail_entries`]). Each row produces at most one runtime
/// `dyn Guardrail`. Failures (invalid regex, etc.) are logged and the
/// row is skipped — same contract the loader uses for malformed etcd
/// rows.
///
/// `bedrock_endpoint_url` is the deployment-wide override for the
/// AWS Bedrock endpoint URL (sourced from
/// `aibp_core::Config::bedrock_endpoint_url`). `None` → SDK
/// default (real AWS Bedrock); `Some(url)` → every kind=bedrock
/// dispatcher built from this snapshot is pointed at `url`.
pub fn build_chain_from_snapshot(
    table: &ResourceTable<DomainGuardrail>,
    bedrock_endpoint_url: Option<&str>,
    embedder: &GuardrailEmbedderSlot,
) -> GuardrailChain {
    build_chain_from_snapshot_reported(
        table,
        bedrock_endpoint_url,
        embedder,
        &mut GuardrailInstances::default(),
    )
    .0
}

fn build_chain_from_snapshot_reported(
    table: &ResourceTable<DomainGuardrail>,
    bedrock_endpoint_url: Option<&str>,
    embedder: &GuardrailEmbedderSlot,
    instances: &mut GuardrailInstances,
) -> (GuardrailChain, Vec<GuardrailBuildRejection>) {
    let mut chain: Vec<(String, Arc<dyn Guardrail>, GuardrailInputMessages)> = Vec::new();
    // `applied` mirrors `chain` 1:1 — the `{kind, hook}` of each member that
    // actually materialised, for applied-guardrail telemetry (#379). Pushed
    // only on the `Ok(Some)` path so inert/invalid rows (which never join the
    // chain) never show up as "governed this request".
    let mut applied: Vec<AppliedGuardrail> = Vec::new();
    let mut rejected = Vec::new();

    let entries = sorted_guardrail_entries(table);
    for entry in entries.iter() {
        let row = &entry.value;
        if !row.enabled {
            continue;
        }
        match instances.instance(
            entry,
            bedrock_endpoint_url,
            embedder,
            &mut BuildReuse::default(),
        ) {
            Ok(Some(g)) => {
                chain.push((row.name.clone(), g, row.input_messages));
                applied.push(applied_for(row));
            }
            Ok(None) => {
                // Rule was technically valid but inert (e.g. empty
                // keyword list). Skip silently — operators see this
                // shape when they're staging a rule.
            }
            Err(rejection) => rejected.push(rejection),
        }
    }

    instances.retain_present(table);
    (GuardrailChain::new_with_applied(chain, applied), rejected)
}

/// One enabled guardrail row that would not join the chain.
///
/// Returned by [`unbuildable_guardrail_rows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnbuildableGuardrailRow {
    /// Operator-facing row name, as written in the configuration.
    pub name: String,
    /// Why the row does not build, in the same wording the boot log uses.
    /// A `kind: custom` script error carries the engine's line and column.
    pub reason: String,
}

/// Report the enabled guardrail rows in `table` whose configuration does
/// not build — [`build_chain_from_snapshot`]'s error arm, made returnable.
///
/// The gateway logs those errors, reports them through config status, and
/// keeps serving. A pre-deployment check still needs a synchronous report:
/// the row silently not existing is the defect, even though the file itself
/// loaded successfully.
///
/// [`BuildError::EmbedderUnavailable`] is deliberately excluded. The
/// embedding dispatcher is a runtime capability, not part of the
/// configuration, so a `kind: semantic` row fails to build here for a
/// reason that says nothing about the file being checked.
pub fn unbuildable_guardrail_rows(
    table: &ResourceTable<DomainGuardrail>,
    bedrock_endpoint_url: Option<&str>,
) -> Vec<UnbuildableGuardrailRow> {
    let embedder = GuardrailEmbedderSlot::none();
    sorted_guardrail_entries(table)
        .iter()
        .filter(|entry| entry.value.enabled)
        .filter_map(
            |entry| match build_one(&entry.value, bedrock_endpoint_url, &embedder) {
                Ok(_) => None,
                Err(BuildError::EmbedderUnavailable) => None,
                Err(err) => Some(UnbuildableGuardrailRow {
                    name: entry.value.name.clone(),
                    reason: err.to_string(),
                }),
            },
        )
        .collect()
}

/// The `{kind, hook}` telemetry descriptor for a guardrail row that
/// materialised into a chain (#379). Captured here — the build points are the
/// only place the domain row's `kind` + `hook_point` are in scope alongside
/// the runtime guardrail. `hook` is the configured hook_point, not a
/// per-request verdict (v1 records the attached set, not which side fired).
fn applied_for(row: &DomainGuardrail) -> AppliedGuardrail {
    AppliedGuardrail {
        kind: row.config.kind_str().to_owned(),
        hook: row.hook_point.as_str().to_owned(),
    }
}

/// Runtime guardrail instances kept across index/chain rebuilds.
///
/// One instance per guardrail ROW, shared by every attachment that
/// references it and reused by the next build unless the row itself
/// changed. Constructing a network-backed guardrail builds a
/// `reqwest::Client`, and every one of those reloads the operating
/// system's CA store; doing that once per attachment on every rebuild is
/// what a rebuild actually costs (AIBP-Cloud#1542).
///
/// Row identity is the `Arc` the snapshot holds, not the etcd revision:
/// the copy-on-write publish shares row `Arc`s with the previous
/// snapshot, so an unchanged row is literally the same allocation, and
/// that holds for the declarative resources file too, where revisions
/// carry no meaning. The memo keeps its own `Arc` on each row it
/// remembers, so an address can never be recycled underneath it.
#[derive(Default)]
struct GuardrailInstances {
    by_id: std::collections::HashMap<String, MemoSlot>,
}

struct MemoSlot {
    row: Arc<aibp_core::resource::ResourceEntry<DomainGuardrail>>,
    outcome: Result<Option<Arc<dyn Guardrail>>, GuardrailBuildRejection>,
}

/// How much of a build was construction and how much was reuse. Logged so
/// an operator (and the e2e suite) can see that an unrelated
/// configuration write did not reconstruct anything.
#[derive(Debug, Default, Clone, Copy)]
struct BuildReuse {
    constructed: usize,
    reused: usize,
}

impl GuardrailInstances {
    fn instance(
        &mut self,
        entry: &Arc<aibp_core::resource::ResourceEntry<DomainGuardrail>>,
        bedrock_endpoint_url: Option<&str>,
        embedder: &GuardrailEmbedderSlot,
        reuse: &mut BuildReuse,
    ) -> Result<Option<Arc<dyn Guardrail>>, GuardrailBuildRejection> {
        if let Some(slot) = self.by_id.get(&entry.id) {
            if Arc::ptr_eq(&slot.row, entry) {
                reuse.reused += 1;
                return slot.outcome.clone();
            }
        }
        reuse.constructed += 1;
        let outcome = match build_one(&entry.value, bedrock_endpoint_url, embedder) {
            Ok(built) => Ok(built),
            Err(err) => {
                tracing::warn!(
                    guardrail_id = %entry.id,
                    guardrail_name = %entry.value.name,
                    error = %err,
                    "skipping guardrail with invalid config",
                );
                Err(GuardrailBuildRejection {
                    id: entry.id.clone(),
                    reason: err.status_reason(),
                })
            }
        };
        self.by_id.insert(
            entry.id.clone(),
            MemoSlot {
                row: Arc::clone(entry),
                outcome: outcome.clone(),
            },
        );
        outcome
    }

    /// Forget rows the snapshot no longer carries, so create/delete churn
    /// cannot grow the memo without bound.
    fn retain_present(&mut self, guardrails: &ResourceTable<DomainGuardrail>) {
        self.by_id
            .retain(|id, _| guardrails.get_by_id(id).is_some());
    }
}

/// Build the runtime guardrail for a row, applying its `enforcement_mode`.
///
/// `block` (the default) returns the guardrail as-is; `monitor` wraps it
/// in [`MonitorGuardrail`] so it observes violations without blocking.
///
/// Monitor mode is unconditional: a monitored row never blocks, for any
/// reason. What to do about a failed evaluation is `fail_open`'s job, and
/// a monitored row does not act on that decision either — an operator who
/// wants an unreachable provider to refuse traffic is asking for
/// enforcement, which is what `block` mode is.
fn build_one(
    row: &DomainGuardrail,
    bedrock_endpoint_url: Option<&str>,
    embedder: &GuardrailEmbedderSlot,
) -> Result<Option<Arc<dyn Guardrail>>, BuildError> {
    Ok(build_one_inner(row, bedrock_endpoint_url, embedder)?
        .map(|g| apply_enforcement_mode(row, g)))
}

/// Wrap `inner` per the row's `enforcement_mode`. See [`build_one`].
fn apply_enforcement_mode(row: &DomainGuardrail, inner: Arc<dyn Guardrail>) -> Arc<dyn Guardrail> {
    match row.enforcement_mode.as_str() {
        "block" => inner,
        "monitor" => Arc::new(MonitorGuardrail {
            row_name: row.name.clone(),
            kind: row.config.kind_str(),
            inner,
        }),
        other => {
            tracing::warn!(
                guardrail_name = %row.name,
                enforcement_mode = %other,
                "unknown enforcement_mode; treating as 'block'",
            );
            inner
        }
    }
}

fn build_one_inner(
    row: &DomainGuardrail,
    bedrock_endpoint_url: Option<&str>,
    embedder: &GuardrailEmbedderSlot,
) -> Result<Option<Arc<dyn Guardrail>>, BuildError> {
    match &row.config {
        GuardrailKind::Keyword(cfg) => {
            if cfg.patterns.is_empty() {
                return Ok(None);
            }
            let mut rules = Vec::with_capacity(cfg.patterns.len());
            for p in &cfg.patterns {
                let rule = match p {
                    KeywordPattern::Literal(s) => KeywordRule::literal(s.clone()),
                    KeywordPattern::Regex(s) => {
                        KeywordRule::regex(s).map_err(|e| BuildError::InvalidRegex {
                            field: "patterns[].value",
                            pattern: s.clone(),
                            source: e,
                        })?
                    }
                };
                rules.push(rule);
            }
            // Map domain hook_point onto the runtime KeywordBlocklist
            // constructors. `Both` is the default; the input/output
            // narrowed forms exist for rules that are too expensive
            // to run on the other side.
            let blocklist = match row.hook_point {
                GuardrailHookPoint::Input => KeywordBlocklist::input_only(rules),
                GuardrailHookPoint::Output => KeywordBlocklist::output_only(rules),
                GuardrailHookPoint::Both => KeywordBlocklist::new(rules),
            };
            Ok(Some(Arc::new(blocklist.with_fail_open(row.fail_open))))
        }
        GuardrailKind::Pii(cfg) => {
            if cfg.detectors.is_empty() && cfg.custom_patterns.is_empty() {
                return Ok(None);
            }
            let default_action =
                PiiAction::parse(&cfg.default_action).ok_or_else(|| BuildError::InvalidValue {
                    field: "default_action",
                    value: cfg.default_action.clone(),
                })?;
            let mut rules: Vec<PiiRule> =
                Vec::with_capacity(cfg.detectors.len() + cfg.custom_patterns.len());
            for d in &cfg.detectors {
                let action = match d.action.as_deref() {
                    None => default_action,
                    Some(s) => PiiAction::parse(s).ok_or_else(|| BuildError::InvalidValue {
                        field: "detectors[].action",
                        value: s.to_owned(),
                    })?,
                };
                let rule = builtin_rule(&d.detector_type, action).ok_or_else(|| {
                    BuildError::InvalidValue {
                        field: "detectors[].type",
                        value: d.detector_type.clone(),
                    }
                })?;
                rules.push(rule);
            }
            for p in &cfg.custom_patterns {
                let action = match p.action.as_deref() {
                    None => default_action,
                    Some(s) => PiiAction::parse(s).ok_or_else(|| BuildError::InvalidValue {
                        field: "custom_patterns[].action",
                        value: s.to_owned(),
                    })?,
                };
                // `replacement` only means something to a mask rewrite; on a
                // block-action pattern it would be accepted-but-unread config
                // (the #962 class), so the row is rejected instead. cp-api
                // validates the same combination at write time; this covers
                // the declarative-file source and defends the invariant.
                if p.replacement.is_some() && action == PiiAction::Block {
                    return Err(BuildError::ReplacementOnBlock {
                        name: p.name.clone(),
                    });
                }
                let rule = PiiRule::new(p.name.clone(), &p.regex, action, None)
                    .map_err(|e| BuildError::InvalidRegex {
                        field: "custom_patterns[].regex",
                        pattern: p.regex.clone(),
                        source: e,
                    })?
                    .with_replacement(p.replacement.clone());
                rules.push(rule);
            }
            let on_exceeded_fail_open = cfg.on_buffer_exceeded == "fail_open";
            let g = PiiGuardrail::new(
                rules,
                row.hook_point,
                usize::try_from(cfg.max_buffer_bytes).unwrap_or(usize::MAX),
                on_exceeded_fail_open,
            )
            .with_fail_open(row.fail_open);
            Ok(Some(Arc::new(g)))
        }
        #[cfg(feature = "bedrock")]
        GuardrailKind::Bedrock(cfg) => {
            // Phase 2: build the AWS-SDK-backed dispatcher. cp-api
            // already decrypted the secret at projection time, so
            // the BedrockConfig in the snapshot carries plaintext
            // credentials. The endpoint URL is forwarded from
            // bootstrap config (Config.bedrock_endpoint_url).
            let g = crate::bedrock::BedrockGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
                bedrock_endpoint_url.map(str::to_owned),
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "bedrock"))]
        GuardrailKind::Bedrock(_) => {
            // Built without --features bedrock. Skip + warn so an
            // operator who happens to deploy a Bedrock row to a
            // pruned-build DP sees the misconfig in logs.
            Err(BuildError::FeatureDisabled("bedrock"))
        }
        #[cfg(feature = "azure-content-safety")]
        GuardrailKind::AzureContentSafety(cfg) => {
            // P1: HTTP-based Prompt Shield dispatcher. cp-api already
            // decrypted the api_key at projection time; the config carries
            // plaintext. No deployment-wide endpoint override needed —
            // the endpoint is per-row (each customer has their own Azure CS
            // resource).
            let g = crate::prompt_shield::PromptShieldGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "azure-content-safety"))]
        GuardrailKind::AzureContentSafety(_) => {
            // Built without --features azure-content-safety. Skip + warn.
            Err(BuildError::FeatureDisabled("azure-content-safety"))
        }
        #[cfg(feature = "azure-content-safety")]
        GuardrailKind::AzureContentSafetyTextModeration(cfg) => {
            // P2: HTTP-based text:analyze dispatcher. cp-api already
            // decrypted the api_key at projection time; the config carries
            // plaintext. Endpoint is per-row (each customer's own resource).
            let g = crate::text_moderation::TextModerationGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "azure-content-safety"))]
        GuardrailKind::AzureContentSafetyTextModeration(_) => {
            Err(BuildError::FeatureDisabled("azure-content-safety"))
        }
        #[cfg(feature = "aliyun-text-moderation")]
        GuardrailKind::AliyunTextModeration(cfg) => {
            // #603: HTTP-based TextModerationPlus dispatcher. cp-api already
            // decrypted the access_key_secret at projection time; the config
            // carries plaintext. Endpoint is per-row (derived from the row's
            // region, or an explicit override for tests/dev).
            let g = crate::aliyun::AliyunTextModerationGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "aliyun-text-moderation"))]
        GuardrailKind::AliyunTextModeration(_) => {
            Err(BuildError::FeatureDisabled("aliyun-text-moderation"))
        }
        #[cfg(feature = "aliyun-text-moderation")]
        GuardrailKind::AliyunAiGuardrail(cfg) => {
            // #1070: MultiModalGuard dispatcher (Aliyun AI Guardrails — a
            // different product from TextModerationPlus above, same signing
            // scheme). cp-api already decrypted the access_key_secret at
            // projection time; the config carries plaintext.
            let g = crate::aliyun_ai_guardrail::AliyunAiGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "aliyun-text-moderation"))]
        GuardrailKind::AliyunAiGuardrail(_) => {
            Err(BuildError::FeatureDisabled("aliyun-text-moderation"))
        }
        #[cfg(feature = "lakera")]
        GuardrailKind::Lakera(cfg) => {
            // #52: HTTP-based /v2/guard dispatcher. cp-api already decrypted
            // the api_key at projection time; the config carries plaintext.
            // Endpoint is per-row (default api.lakera.ai, overridable for
            // regional/self-hosted deployments and tests).
            let g = crate::lakera::LakeraGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "lakera"))]
        GuardrailKind::Lakera(_) => Err(BuildError::FeatureDisabled("lakera")),
        #[cfg(feature = "openai-moderation")]
        GuardrailKind::OpenaiModeration(cfg) => {
            // #52: HTTP-based /moderations dispatcher. cp-api already
            // decrypted the api_key at projection time; the config carries
            // plaintext. Endpoint is per-row (default api.openai.com/v1).
            // Moderation scores are 0..=1; a threshold outside that range
            // can never (or always) fire, so reject the row rather than
            // silently running a policy the operator didn't intend.
            for (category, threshold) in &cfg.category_thresholds {
                if !(0.0..=1.0).contains(threshold) {
                    return Err(BuildError::InvalidValue {
                        field: "category_thresholds",
                        value: format!("{category}={threshold}"),
                    });
                }
            }
            let g = crate::openai_moderation::OpenaiModerationGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "openai-moderation"))]
        GuardrailKind::OpenaiModeration(_) => Err(BuildError::FeatureDisabled("openai-moderation")),
        #[cfg(feature = "presidio")]
        GuardrailKind::Presidio(cfg) => {
            // #52: analyze→anonymize dispatcher against customer-run
            // Presidio containers (no vendor secret). The enum-ish fields
            // (`default_action`, per-entity actions, `operator`) are
            // resolved here so a typo can't silently weaken the policy.
            let default_action =
                PiiAction::parse(&cfg.default_action).ok_or_else(|| BuildError::InvalidValue {
                    field: "default_action",
                    value: cfg.default_action.clone(),
                })?;
            let mut entity_actions = std::collections::BTreeMap::new();
            for e in &cfg.entities {
                if let Some(s) = e.action.as_deref() {
                    let action = PiiAction::parse(s).ok_or_else(|| BuildError::InvalidValue {
                        field: "entities[].action",
                        value: s.to_owned(),
                    })?;
                    entity_actions.insert(e.entity_type.to_uppercase(), action);
                }
            }
            let anonymizers = crate::presidio::operator_config(&cfg.operator).ok_or_else(|| {
                BuildError::InvalidValue {
                    field: "operator",
                    value: cfg.operator.clone(),
                }
            })?;
            let g = crate::presidio::PresidioGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
                default_action,
                entity_actions,
                anonymizers,
            );
            Ok(Some(Arc::new(g)))
        }
        #[cfg(not(feature = "presidio"))]
        GuardrailKind::Presidio(_) => Err(BuildError::FeatureDisabled("presidio")),
        GuardrailKind::Semantic(cfg) => {
            // A row with neither list can never reach a verdict. Skipping
            // it here (rather than letting it screen every request to
            // discover that) keeps it exactly as inert as an empty
            // keyword blocklist.
            if cfg.deny_examples.is_empty() && cfg.allow_examples.is_empty() {
                return Ok(None);
            }
            // Unlike the compile-time kinds, this one needs a RUNTIME
            // capability the guardrails crate cannot supply itself: a
            // dispatcher for the `embedding`-kind Model the row names.
            // Without one the row is skipped and warned rather than
            // silently admitting everything it was meant to screen.
            let Some(embedder) = embedder.get() else {
                return Err(BuildError::EmbedderUnavailable);
            };
            let g = crate::semantic::SemanticGuardrail::new(
                &row.name,
                cfg,
                row.hook_point,
                row.fail_open,
                Arc::clone(embedder),
            );
            Ok(Some(Arc::new(g)))
        }
        GuardrailKind::Custom(cfg) => {
            // A whitespace-only script clears the schema's `minLength: 1`
            // and reaches here; an omitted or empty one is refused by BOTH
            // schemas, so it never gets this far. It must not build: an
            // empty module parses, exports no hook, and every hook would
            // return Allow — a row that looks configured and screens
            // nothing.
            if cfg.script.trim().is_empty() {
                return Err(BuildError::InvalidValue {
                    field: "script",
                    value: String::new(),
                });
            }
            // Compiling here (rather than on the first request that hits
            // the row) keeps the refusal off the request path: it parses
            // only, so nothing the operator wrote runs on the config-apply
            // path. The refusal is logged and published through config
            // status; `aibp validate` reports it synchronously, and cp-api's
            // own esbuild pass catches it at save time.
            let g = crate::custom::CustomGuardrail::new(
                row.name.clone(),
                cfg,
                row.hook_point,
                row.fail_open,
                embedder.clone(),
            )
            .map_err(BuildError::ScriptCompile)?;
            Ok(Some(Arc::new(g)))
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum BuildError {
    #[error("invalid regex {pattern:?}: {source}")]
    InvalidRegex {
        field: &'static str,
        pattern: String,
        source: regex::Error,
    },
    /// An enum-ish config field carrying a value the DP doesn't know
    /// (unknown built-in detector id, unrecognised action). The row is
    /// skipped + warned rather than silently running a weaker policy.
    #[error("invalid {field} value {value:?}")]
    InvalidValue { field: &'static str, value: String },
    /// A `custom_patterns[].replacement` on a pattern whose effective
    /// action is `block` — the replacement would never be read (never
    /// half-honor a knob, #963). Carries the pattern NAME only, never
    /// the replacement text or a matched value.
    #[error(
        "custom_patterns[].replacement requires action=mask (pattern {name:?} resolves to block)"
    )]
    ReplacementOnBlock { name: String },
    /// A guardrail kind whose runtime dispatch was compiled out via
    /// feature flags (e.g. a pruned build that excluded `--features bedrock`
    /// or `--features azure-content-safety`). The chain treats the row as
    /// disabled and the warn log surfaces the kind name so the misconfig is visible.
    ///
    /// Always declared in the enum (not behind `#[cfg]`) so `build_one` can
    /// reference it from any `not(feature = "…")` arm. When all features are
    /// enabled (the default), the variant exists but is never constructed —
    /// the dead_code lint is suppressed below.
    #[allow(dead_code)]
    #[error("guardrail kind {0:?} not compiled into this build; treating row as disabled")]
    FeatureDisabled(&'static str),
    /// A `kind: "semantic"` row built by a caller that supplied no
    /// embedding dispatcher. The operator fix is not a node repair:
    /// nothing is missing from the node, the chain was built outside
    /// the proxy (a bare unit-test construction, a tool that only wants
    /// the compile-time kinds).
    #[error(
        "no embedding dispatcher available for the semantic guardrail; \
         treating row as disabled"
    )]
    EmbedderUnavailable,
    /// A `kind: "custom"` row whose script does not compile. Carries the
    /// engine's own message, which names the offending line and column, so
    /// the operator sees the same diagnostic their editor would show.
    #[error("custom guardrail script does not compile: {0}")]
    ScriptCompile(crate::custom::CompileError),
}

impl BuildError {
    /// Bounded, value-free diagnostic for unauthenticated status surfaces.
    /// Detailed values remain in the local warning log and validation output.
    fn status_reason(&self) -> String {
        let (category, field) = match self {
            Self::InvalidRegex { field, .. } => ("invalid_regex", *field),
            Self::InvalidValue { field, .. } => ("invalid_value", *field),
            Self::ReplacementOnBlock { .. } => {
                ("incompatible_fields", "custom_patterns[].replacement")
            }
            Self::FeatureDisabled(_) => ("feature_disabled", "kind"),
            Self::EmbedderUnavailable => ("runtime_unavailable", "embedding_model"),
            Self::ScriptCompile(_) => ("compile_failed", "script"),
        };
        format!("guardrail runtime build failed: {category} at config.{field}")
    }
}

/// `enforcement_mode: monitor` decorator. Runs the wrapped guardrail exactly
/// as configured but never blocks: a `Block` verdict is logged (the operator's
/// audit signal — "this rule WOULD have blocked") and downgraded to `Allow`.
/// `Allow` and `Bypass` pass through unchanged.
///
/// `runs_on_output` delegates to the inner guardrail so a monitor-mode output
/// rule still gets its `check_output` called and can record what it observed.
/// `stream_output_policy` is forced to `EndOfStreamCheck`, though: a guardrail
/// that can never block must not make the streamed response hold back —
/// monitor mode observes at end-of-stream without adding hold-back latency,
/// and it can never weaken a *blocking* peer's hold-back (the chain folds to
/// the strictest member).
/// Monitor-hit action for a suppressed mask a real run would have applied.
const ACTION_WOULD_MASK: &str = "would_mask";
/// Monitor-hit action for a mask rule that matched at a call site with no
/// channel to write a mask back: enforcing the rule would not mask either.
const ACTION_WOULD_MASK_UNSUPPORTED: &str = "would_mask_unsupported";

struct MonitorGuardrail {
    row_name: String,
    /// Code-owned discriminator used to replace the inner Block reason in
    /// usage telemetry. Inner reasons can contain operator patterns, remote
    /// category names, or custom-script data and remain in ops logs only.
    kind: &'static str,
    inner: Arc<dyn Guardrail>,
}

impl MonitorGuardrail {
    /// Log the mask counts a monitor-mode redacting guardrail WOULD have
    /// applied. Counts carry detector names only, never matched values.
    fn observe_redaction(&self, hook: &'static str, r: Option<Redaction>) {
        if let Some(r) = r {
            tracing::info!(
                guardrail_name = %self.row_name,
                hook,
