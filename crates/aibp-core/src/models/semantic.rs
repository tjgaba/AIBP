//! Semantic-routing config attached to a [`Model`](super::Model).
//!
//! When a Model carries a `semantic` block, the proxy treats it as a
//! virtual router that picks a target by the *meaning* of the request,
//! rather than by health/weight ([`Routing`](super::Routing)) or by
//! fanning out to a panel ([`EnsembleConfig`](super::EnsembleConfig)).
//!
//! Per request the proxy embeds the latest user message via the
//! `embedding_model`, scores it against each route's example embeddings
//! (cosine, aggregated per route), and dispatches to the highest route
//! whose score clears its threshold — or to `default` when none does.
//! Route example vectors are populated lazily during request handling and
//! cached. A cold route request passes its prompt and every distinct uncached
//! route-example text as one logical embedding batch. Providers without batch
//! support may issue multiple upstream calls (Bedrock Titan does). In steady
//! state, the batch contains only the prompt, followed by local arithmetic.
//!
//! A router that carries a `classifier` block decides differently: the
//! latest user message is sent once to a hosted decision model, which
//! picks one of the configured routes by its `description`. The embedding
//! fields, `match`, and the per-route `examples` / `threshold` do not
//! apply in that mode and are rejected there.
//!
//! Routes reference direct Models by `display_name`, the same way routing
//! targets and ensemble panel members do. Mutual exclusivity with the
//! direct-upstream fields, `routing`, and `ensemble` is enforced by the
//! runtime schema (`super::schema`), not by this type.

use serde::{Deserialize, Serialize};

/// Distance metric used to compare the request embedding against route
/// example embeddings. v1 supports cosine only.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    /// Cosine similarity — higher is more similar.
    #[default]
    Cosine,
}

/// How a request's per-example similarity scores collapse into one score
/// for the route. v1 uses `max` (the single best-matching example),
/// chosen for explainability — the UI surfaces "the top matching example"
/// — over semantic-router's default sum/mean-over-top_k.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Aggregation {
    /// Route score = the highest cosine across its examples.
    #[default]
    Max,
}

/// One semantic route: a labeled set of example utterances whose
/// embeddings define the route. A request that scores high enough against
/// them dispatches to `target`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct SemanticRoute {
    /// Operator-facing route label. Surfaced in access logs (e.g.
    /// `prod-chat -> route:legal`), and in the `x-aibp-route` response
    /// header only when `proxy.expose_debug_headers` is enabled.
    #[schemars(length(min = 1))]
    pub name: String,
    /// Direct model alias that receives traffic matching this route.
    /// Read only when `target_id` is absent.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    #[schemars(length(min = 1))]
    pub target: String,
    /// Resource id of the direct model that receives traffic matching this
    /// route. Present, it is authoritative and `target` is ignored: the id
    /// is resolved against the models in the current configuration, so
    /// renaming that model keeps this route pointing at it with no edit to
    /// this document. An id resolving to no model is a route target that
    /// does not exist, exactly as a `target` naming no model is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub target_id: Option<String>,
    /// What requests this route handles. With a `classifier`, this is
    /// the text the decision model reads to pick the route, and it is
    /// required. Without one, it is documentation only: routes are
    /// matched on `examples`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub description: Option<String>,
    /// Example utterances that define this route. AIBP caches their vectors
    /// lazily. A cold route request passes its prompt and every distinct
    /// uncached example text as one logical embedding batch. Providers without
    /// batch support may issue multiple upstream calls (Bedrock Titan does).
    /// Required, with at least one example, when the router has no
    /// `classifier`; not accepted when it has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(min = 1), inner(length(min = 1)))]
    pub examples: Vec<String>,
    /// Per-route similarity threshold. A request matches this route only
    /// when its aggregated score is `>=` this value. When omitted, the
    /// router-level threshold applies. Not accepted with a `classifier`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub threshold: Option<f32>,
}

impl SemanticRoute {
    /// The display name of the model this route dispatches to, resolved
    /// against the current configuration: `target_id` when it is set,
    /// `target` otherwise.
    pub fn target_ref<'a>(&'a self, snapshot: &super::AibpSnapshot) -> std::borrow::Cow<'a, str> {
        super::resolve_model_ref(snapshot, &self.target, self.target_id.as_deref())
    }
}

/// Matching parameters shared across every route in a semantic router.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct SemanticMatch {
    /// Similarity metric. v1: cosine.
    #[serde(default)]
    pub distance_metric: DistanceMetric,
    /// Per-example score aggregation. v1: max.
    #[serde(default)]
    pub aggregation: Aggregation,
    /// Default similarity threshold for routes that do not set their own
    /// `threshold`. Higher is stricter.
    #[schemars(range(min = 0.0, max = 1.0))]
    pub threshold: f32,
}

/// Mode for an enum-only failure policy: route to the router's `default`,
/// or fail the request with `503`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingFailureMode {
    /// Route to the semantic router's `default` model.
    #[default]
    Default,
    /// Reject the request with `503`.
    Fail,
}
