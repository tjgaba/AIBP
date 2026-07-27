//! Virtual-routing config attached to a [`Model`](super::Model).
//!
//! When a Model carries a `routing` block, the proxy treats it as a
//! pointer to other Models. Per-request the proxy picks one target via
//! the configured strategy and dispatches through that target's bridge.
//! Failures may retry the current target and then fall back to later
//! targets.
//!
//! Targets partition into **priority tiers** first (`priority`, higher
//! value preferred — the APISIX node-priority convention): the strategy
//! orders targets *within* each tier, tiers concatenate best-first, and a
//! lower tier is only reached when every higher-tier target failed or is
//! unavailable. All targets default to priority `0`, so priority is inert
//! unless configured.
//!
//! Positional strategies pick a *starting* target per tier, then walk
//! forward on failure:
//! - `round_robin`: smooth weighted round-robin over target `weight`s
//!   (equal weights degrade to a plain declaration-order cycle).
//! - `consistent_hash`: ketama-style consistent hashing of the request's
//!   hash key (see [`HashOnSource`]) over the tier's targets, `weight`
//!   scaling each target's share of the ring. The same key keeps landing
//!   on the same target; on failure the walk follows the ring, so only
//!   the failed target's keys move.
//! - `failover`: always start at the first target; only move down the
//!   list on failure. Declaration order is the priority order.
//!
//! Metric-ordered strategies rank targets by a runtime signal within each
//! tier and attempt them best-first, falling forward down the ranked order:
//! - `least_cost`: cheapest target first, by the target model's resolved
//!   price (combined input+output per-1K) — the `pricing` document its
//!   `pricing_key` names, or its inline `cost`. Targets with no price at
//!   all rank last.
//! - `least_latency`: fastest target first, by a moving average of recent
//!   observed upstream latency (time-to-first-token for streaming). Targets
//!   with no latency samples yet rank first so they get probed.
//! - `least_busy`: least-loaded target first, by in-flight requests
//!   divided by target `weight` (the APISIX least_conn score).
//!
//! See [`RoutingStrategy::is_metric_based`].

use serde::{Deserialize, Serialize};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RoutingStrategy {
    /// Smooth weighted round-robin over target `weight`s. Equal (or absent)
    /// weights degrade to a plain declaration-order cycle.
    RoundRobin,
    /// Ketama-style consistent hashing of the request's hash key (see
    /// `hash_on`) over the targets, `weight` scaling each target's share of
    /// the ring. The same key keeps landing on the same target while it is
    /// healthy; on failure the walk follows the ring so only the failed
    /// target's keys move.
    ConsistentHash,
    /// Always start with the first target and move to later targets only
    /// after failure.
    #[default]
    Failover,
    /// Rank targets cheapest-first by the target model's resolved price
    /// (combined input+output per-1K), then fall forward. A target is
    /// priced by the `pricing` document its `pricing_key` names, or by
    /// its inline `cost` when it names none; a target with no price at
    /// all ranks last.
    LeastCost,
    /// Rank targets fastest-first by a moving average of recent observed
    /// upstream latency (time-to-first-token for streaming), then fall
    /// forward. Targets with no samples yet rank first so they get probed.
    LeastLatency,
    /// Rank targets least-loaded-first by in-flight requests divided by
    /// target `weight` (the APISIX least_conn score), then fall forward.
    LeastBusy,
}

/// Which request attribute a [`HashOnSource`] reads the hash key from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HashOnType {
    /// A request header, named by `name`.
    Header,
    /// A cookie from the request's `Cookie` header, named by `name`.
    Cookie,
    /// The caller's API key id.
    ApiKey,
    /// The caller's resolved client IP (honouring the trusted-proxy
    /// configuration).
    ClientIp,
}

/// One source for the `consistent_hash` hash key. Sources are tried in
/// order; the first one that yields a non-empty value wins.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct HashOnSource {
    /// Which request attribute supplies the hash key.
    #[serde(rename = "type")]
    pub source_type: HashOnType,
    /// The header or cookie name to read. Required for `header` and
    /// `cookie` sources; not accepted for `api_key` or `client_ip`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub name: Option<String>,
}

impl HashOnSource {
    pub fn header(name: impl Into<String>) -> Self {
        Self {
            source_type: HashOnType::Header,
            name: Some(name.into()),
        }
    }

    pub fn cookie(name: impl Into<String>) -> Self {
        Self {
            source_type: HashOnType::Cookie,
            name: Some(name.into()),
        }
    }

    pub fn api_key() -> Self {
        Self {
            source_type: HashOnType::ApiKey,
            name: None,
        }
    }

    pub fn client_ip() -> Self {
        Self {
            source_type: HashOnType::ClientIp,
            name: None,
        }
    }
}

/// Default hash-key chain when `hash_on` is not configured: the
/// `x-aibp-routing-key` request header, falling back to the caller's API
/// key id.
pub fn default_hash_on() -> Vec<HashOnSource> {
    vec![
        HashOnSource::header("x-aibp-routing-key"),
        HashOnSource::api_key(),
    ]
}

impl RoutingStrategy {
    /// Whether the strategy ranks the full target set by a runtime metric
    /// (rather than picking a start index and walking positionally). These
    /// strategies are ordered after target resolution, where each target's
    /// Model and runtime state are available.
    pub fn is_metric_based(&self) -> bool {
        matches!(
            self,
            RoutingStrategy::LeastCost | RoutingStrategy::LeastLatency | RoutingStrategy::LeastBusy
        )
    }
}

/// One destination in a routing configuration. The target model is named
/// either by `model` (its display name) or by `model_id` (its resource
/// id); a target must carry at least one of the two.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct RoutingTarget {
    /// Model alias for a direct model that can receive routed traffic.
    /// Read only when `model_id` is absent.
    ///
    /// Defaulted at the type level and required by the schemas instead —
    /// as one half of a "`model` or `model_id`" alternative, so a target
    /// naming its model by id alone validates while one naming it neither
    /// way is still rejected.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    #[schemars(length(min = 1))]
    pub model: String,
    /// Resource id of the direct model that can receive routed traffic.
    /// Present, it is authoritative and `model` is ignored: the id is
    /// resolved against the models in the current configuration and the
    /// name it resolves to is the target, so renaming that model keeps
    /// this target pointing at it with no edit to this document. An id
    /// resolving to no model is a target that does not exist, exactly as
    /// a `model` naming no model is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub model_id: Option<String>,
    /// Target weight, default `1`. Used by `round_robin` (rotation share),
    /// `consistent_hash` (share of the hash ring), and `least_busy`
    /// (in-flight divided by weight). `failover`, `least_cost`, and
    /// `least_latency` accept the field but do not use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<u32>,
    /// Priority tier, default `0`; a higher value is preferred (the APISIX
    /// node-priority convention — give backup targets `-1`). The strategy
    /// orders targets within each tier; a lower tier is only tried when
    /// every higher-tier target failed or is unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
    /// Tags for tag/metadata-conditional routing. When a request carries
    /// routing tags, only targets whose tags intersect the request's are
    /// eligible; a target tagged `"default"` is the fallback used when nothing
