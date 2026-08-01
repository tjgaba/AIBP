//! Metric label selections are applied when a series is registered, before
//! counters or distributions accumulate. Filtering scrape text would lose
//! observations when several original series project onto the same labels.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

use metrics::{
    Counter, CounterFn, Gauge, Histogram, Key, KeyName, Label, Metadata, Recorder, SharedString,
    Unit,
};

use crate::metrics::*;
use crate::prometheus::Recorder as PrometheusRecorder;

#[derive(Debug)]
pub struct MetricVariable {
    pub name: &'static str,
    pub description: &'static str,
}

macro_rules! variable {
    ($name:literal, $description:literal) => {
        MetricVariable {
            name: $name,
            description: $description,
        }
    };
}

pub static METRIC_VARIABLES: &[MetricVariable] = &[
    variable!("env_id", "The gateway's AIBP Enterprise or AIBP Cloud environment ID; unknown when not connected to a control plane. Available on every metric."),
    variable!("trigger", "What caused a configuration apply: watch for a coalesced batch of watch events, full for a (re)load of every prefix. On heap-profile dumps: auto for a memory threshold, manual for a request to the debug listener."),
    variable!("endpoint", "The matched route template, without caller-supplied path parameters."),
    variable!("inbound_protocol", "The protocol used by the caller, derived from the matched endpoint."),
    variable!("upstream_protocol", "The wire protocol of the selected provider credential; unknown before upstream selection or for non-LLM traffic."),
    variable!("provider", "The provider kind attributed to this observation; ensemble when no single provider owns the result."),
    variable!("model", "The configured gateway model identity attributed to the observation. Wildcard requests use the configured model pattern. See the metric reference for its request or attempt scope."),
    variable!("upstream_model", "The upstream model identity, bounded to the configured model pattern for wildcard models."),
    variable!("provider_key_id", "The identifier of the selected provider credential. This is an identifier, never its secret."),
    variable!("provider_key_name", "The display name of that same provider credential. Renaming a credential starts a new series when this variable is selected."),
    variable!("api_key_id", "The identifier of the authenticating gateway API key, never its plaintext value."),
    variable!("api_key_name", "The display name of that same API key; unknown when it has none. Renaming the key starts a new series when this variable is selected."),
    variable!("team_id", "The team associated with the authenticating API key."),
    variable!("team_name", "The display name of that same team, read from its teams document; unknown when no document names it. Renaming the team starts a new series when this variable is selected."),
    variable!("user_id", "The member associated with the authenticating API key."),
    variable!("user_name", "The display name of that same member, read from its users document, or from the API key's own user_name when no such document exists; unknown when neither names the member."),
    variable!("stream", "Whether the request asked for streaming, encoded as true or false. Used by the detailed request metrics."),
    variable!("streaming", "Whether the observed request is streaming, encoded as true or false. Used by the request latency histograms."),
    variable!("is_fallback", "Whether request attribution identifies a fallback attempt, encoded as true or false."),
    variable!("status", "The HTTP status code on request and usage-event metrics; the HTTP status class on A2A request metrics."),
    variable!("status_class", "The HTTP status class: 2xx, 3xx, 4xx, 5xx, or other."),
    variable!("status_code", "The HTTP status class on usage-event metrics: 2xx, 3xx, 4xx, 5xx, or other. The status variable retains the exact code."),
    variable!("outcome", "The outcome defined by the metric, such as the request result, cache decision, or request-body-limit result."),
    variable!("client_type", "The classified client name from built-in or configured client_type_rules; never the raw User-Agent."),
    variable!("token_type", "The token count category: input, output, or total. Total already includes the input and output categories."),
    variable!("fallback_model", "The configured fallback model attributed to a routing fallback."),
    variable!("scope", "The scope of the rate-limit decision."),
    variable!("layer", "The layer of the rate-limit decision."),
    variable!("policy_id", "The rate-limit policy identifier, or the metric's missing-policy value."),
    variable!("policy_name", "The name of that same rate-limit policy, or the same missing-policy value as policy_id."),
    variable!("reason", "The bounded reason code defined by the emitting authentication, guardrail, configuration, or exporter metric."),
    variable!("method", "The authentication method used for the credential decision."),
    variable!("result", "The authentication, guardrail execution, or heap-profile dump result, as defined by the metric."),
    variable!("guardrail", "The configured guardrail name."),
    variable!("kind", "The guardrail kind on guardrail metrics, or the resource kind on configuration metrics."),
    variable!("phase", "The guardrail execution phase."),
    variable!("error_type", "The bounded guardrail failure category, or none when no error occurred."),
    variable!("handler", "The usage event's handler family, such as chat, messages, embeddings, or mcp."),
    variable!("policy", "The configured cache policy name."),
    variable!("cause", "The bounded semantic-cache embedding failure cause."),
    variable!("op", "The semantic-cache storage operation."),
    variable!("operation", "The Redis operation or A2A operation, as defined by the metric."),
    variable!("exporter", "The configured observability exporter name. Empty on component metrics other than the exporter queue."),
    variable!("agent", "The registered A2A agent name."),
    variable!("state", "The A2A task state reported by the upstream agent."),
    variable!("hash", "The hash of the applied gateway resource configuration."),
    variable!("stat", "The allocator statistic: allocated, active, resident, mapped, retained, or metadata."),
    variable!("runtime", "The async runtime: control, or tpc-N for thread-per-core proxy worker N."),
    variable!("component", "The in-process store being measured, from a fixed set such as response_cache or log_queue."),
    variable!("side", "Which interval a latency observation measures. On the time-to-first-token metrics: upstream (attempt start to the upstream's first frame) or downstream (request received to the first frame handed to the client). On the end-to-end latency metric: upstream (the upstream duration of the attempt that produced the response) or downstream (the whole request as the client experienced it). Always emitted on the metrics that carry it; it cannot be removed by a label selection."),
];

#[derive(Debug)]
pub struct MetricDefinition {
    pub name: &'static str,
    pub default_labels: &'static [&'static str],
    pub extra_labels: &'static [&'static str],
    pub required_labels: &'static [&'static str],
    /// Emitted whatever the configured selection lists. For a label whose
    /// values are different measurements rather than slices of one, so
    /// dropping it would merge them into a single series. Unlike
    /// `required_labels`, a selection that omits it is still accepted.
    pub always_labels: &'static [&'static str],
}

impl MetricDefinition {
    pub fn supports(&self, label: &str) -> bool {
        label == "env_id"
            || self.default_labels.contains(&label)
            || self.extra_labels.contains(&label)
            || self.always_labels.contains(&label)
    }
}

const REQUEST: &[&str] = &[
    "endpoint",
    "inbound_protocol",
    "upstream_protocol",
    "provider",
    "model",
    "upstream_model",
    "provider_key_id",
    "provider_key_name",
    "api_key_id",
    "team_id",
    "user_id",
    "user_name",
    "stream",
    "is_fallback",
    "status",
    "outcome",
];
const REQUEST_DURATION: &[&str] = &[
    "endpoint",
    "inbound_protocol",
    "upstream_protocol",
    "provider",
    "model",
    "upstream_model",
    "provider_key_id",
    "provider_key_name",
    "api_key_id",
    "team_id",
    "user_id",
    "user_name",
    "stream",
    "status",
    "outcome",
];
const USAGE: &[&str] = &[
    "endpoint",
    "inbound_protocol",
    "upstream_protocol",
    "provider",
    "model",
    "upstream_model",
    "provider_key_id",
    "provider_key_name",
    "api_key_id",
    "team_id",
    "user_id",
    "user_name",
];
const LATENCY: &[&str] = &[
    "env_id",
    "endpoint",
    "model",
    "provider",
    "status_class",
    "streaming",
];
const DEPLOYMENT: &[&str] = &["provider", "model", "upstream_model", "provider_key_id"];
const SIDE_ALWAYS: &[&str] = &["side"];
const BUDGET: &[&str] = &["api_key_id", "team_id", "user_id", "user_name"];
/// The readable names of the caller identity, selectable wherever its ids
/// are. Never defaults: a name is 1:1 with its id, so it adds no series,
/// but adding it to a default would change every existing scrape.
const CALLER_NAMES: &[&str] = &["api_key_name", "team_name"];
/// [`M_LLM_TTFT`]'s default: the usage set with `side` FIRST, the order
/// the family has always rendered in. A default that names no `side` would
/// append it last and reorder every existing series.
const LLM_TTFT: &[&str] = &[
    "side",
    "endpoint",
    "inbound_protocol",
    "upstream_protocol",
    "provider",
    "model",
    "upstream_model",
    "provider_key_id",
    "provider_key_name",
    "api_key_id",
    "team_id",
    "user_id",
    "user_name",
];
/// [`M_REQUEST_E2E_LATENCY_SECONDS`] and [`M_REQUEST_TTFT_SECONDS`] offer
/// the whole usage label set, names included, as extras.
const USAGE_EXTRA: &[&str] = &[
    "endpoint",
    "inbound_protocol",
    "upstream_protocol",
    "provider",
    "model",
    "upstream_model",
    "provider_key_id",
    "provider_key_name",
    "api_key_id",
    "api_key_name",
    "team_id",
    "team_name",
    "user_id",
    "user_name",
];
const COMPONENT: &[&str] = &["component", "exporter"];

macro_rules! metric {
    ($name:ident, $defaults:expr) => {
        MetricDefinition {
            name: $name,
            default_labels: $defaults,
            extra_labels: &[],
            required_labels: &[],
            always_labels: &[],
        }
    };
    ($name:ident, $defaults:expr, extra = $extra:expr) => {
        MetricDefinition {
            name: $name,
            default_labels: $defaults,
            extra_labels: $extra,
            required_labels: &[],
            always_labels: &[],
        }
    };
    ($name:ident, $defaults:expr, required = $required:expr) => {
        MetricDefinition {
            name: $name,
            default_labels: $defaults,
            extra_labels: &[],
            required_labels: $required,
            always_labels: &[],
        }
    };
    ($name:ident, $defaults:expr, always = $always:expr) => {
        MetricDefinition {
            name: $name,
            default_labels: $defaults,
            extra_labels: &[],
            required_labels: &[],
            always_labels: $always,
        }
    };
    ($name:ident, $defaults:expr, extra = $extra:expr, required = $required:expr) => {
        MetricDefinition {
            name: $name,
            default_labels: $defaults,
            extra_labels: $extra,
            required_labels: $required,
            always_labels: &[],
        }
    };
    ($name:ident, $defaults:expr, extra = $extra:expr, always = $always:expr) => {
        MetricDefinition {
            name: $name,
            default_labels: $defaults,
            extra_labels: $extra,
            required_labels: &[],
            always_labels: $always,
        }
    };
}

pub static METRIC_DEFINITIONS: &[MetricDefinition] = &[
    metric!(
        M_REQUESTS_TOTAL,
        &["provider", "model", "status", "outcome"]
    ),
    metric!(M_REQUEST_DURATION, &["provider", "model", "status"]),
    metric!(
        M_RATELIMIT_REJECTIONS,
        &["scope", "layer", "policy_id"],
        extra = &["policy_name"]
    ),
    metric!(M_TOKENS_CONSUMED, &["provider", "model"]),
    metric!(M_LLM_INPUT_TOKENS_TOTAL, USAGE, extra = CALLER_NAMES),
    metric!(M_LLM_OUTPUT_TOKENS_TOTAL, USAGE, extra = CALLER_NAMES),
    metric!(M_LLM_TOTAL_TOKENS_TOTAL, USAGE, extra = CALLER_NAMES),
    metric!(M_LLM_CACHED_INPUT_TOKENS_TOTAL, USAGE, extra = CALLER_NAMES),
    metric!(
        M_LLM_CACHE_READ_INPUT_TOKENS_TOTAL,
        USAGE,
        extra = CALLER_NAMES
    ),
    metric!(
        M_LLM_CACHE_CREATION_INPUT_TOKENS_TOTAL,
        USAGE,
        extra = CALLER_NAMES
    ),
    metric!(M_LLM_REQUESTS_TOTAL, REQUEST, extra = CALLER_NAMES),
    metric!(
        M_LLM_REQUEST_DURATION,
        REQUEST_DURATION,
