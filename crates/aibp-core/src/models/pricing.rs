//! `Pricing` entity — a per-1,000-token price a model refers to by
//! `pricing_key` instead of carrying inline.
//!
//! Pricing documents have their own lifecycle: a price changes far more
//! often than the models priced by it, and one price is usually shared by
//! many models. Two prefixes carry them. The environment prefix
//! (`<prefix>/<env>/pricing/<uuid>`) holds an organization's own
//! overrides; the global prefix (`<prefix>/global/pricing/<uuid>`) holds
//! the catalog every environment reads. An environment document wins over
//! a global one with the same `key`.
//!
//! The gateway resolves the reference on the read path, so a price edit
//! takes effect on the next request without any model document being
//! rewritten.

use arc_swap::ArcSwapOption;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

use crate::models::model::{Model, ModelCost};
use crate::models::snapshot::AibpSnapshot;
use crate::resource::Resource;
use crate::snapshot::ResourceTable;

/// A per-1,000-token price shared by every model that names it.
///
/// A model refers to one of these with `pricing_key`. The gateway looks
/// the price up in the environment's own pricing documents first and in
/// the global catalog second; a model with no `pricing_key`, or one whose
/// key matches no document, falls back to its inline `cost`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Pricing {
    /// Value a model's `pricing_key` is matched against, compared as an
    /// exact string. Conventionally `<provider>/<model_name>`, but the
    /// gateway attaches no meaning to its parts.
    #[schemars(length(min = 1, max = 255))]
    pub key: String,

    /// Prompt token price in USD per 1,000 tokens.
    #[schemars(range(min = 0.0))]
    pub input_per_1k: f64,

    /// Completion token price in USD per 1,000 tokens.
    #[schemars(range(min = 0.0))]
    pub output_per_1k: f64,

    /// Set by the loader from the kine path's UUID segment. Not part of
    /// the wire shape.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

impl Resource for Pricing {
    fn id(&self) -> &str {
        &self.runtime_id
    }

    /// The lookup `key`, not a display name: the name index is what
    /// `pricing_key` resolution reads.
    fn name(&self) -> &str {
        &self.key
    }

    fn kind() -> &'static str {
        "pricing"
    }
}

/// Prices by lookup key, flattened from the two pricing tables.
///
/// Derived state, so it is rebuilt only when the rows behind it change:
/// [`LivePricingIndex`] keys the cached copy on the two tables'
/// generations rather than on the snapshot version, which moves on every
/// published write of any kind (AIBP-Cloud#1542).
#[derive(Debug, Default)]
pub struct PricingIndex {
    by_key: HashMap<String, ModelCost>,
}

impl PricingIndex {
    /// Flatten both tables, environment documents last so one of them
    /// replaces the global document carrying the same `key`.
    pub fn build(snap: &AibpSnapshot) -> Self {
        let global = flatten(&snap.global_pricing);
        let mut by_key: HashMap<String, ModelCost> =
            global.into_iter().map(|(k, v)| (k, v.2)).collect();
        by_key.extend(flatten(&snap.pricing).into_iter().map(|(k, v)| (k, v.2)));
        Self { by_key }
    }

    /// The price a `pricing_key` names, environment documents winning
    /// over global ones. `None` when no document carries the key.
    pub fn get(&self, key: &str) -> Option<&ModelCost> {
        self.by_key.get(key)
    }

    /// The price to charge `model` by: the document its `pricing_key`
    /// names, then the model's own inline `cost`, then nothing.
    ///
    /// Every reader of a model's price goes through here, so ranking and
    /// the usage events cannot disagree about what a model costs.
    pub fn resolve<'a>(&'a self, model: &'a Model) -> Option<&'a ModelCost> {
        model
            .pricing_key
            .as_deref()
            .and_then(|key| self.get(key))
            .or(model.cost.as_ref())
    }

    pub fn len(&self) -> usize {
        self.by_key.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }
}

/// One table's prices by `key`, carrying the revision and id that won.
///
