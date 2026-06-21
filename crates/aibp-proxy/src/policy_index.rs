use std::{collections::HashMap, sync::Arc};

use aibp_core::{
    models::{
        ConditionInput, ConditionLogic, ConditionNode, ConditionOperator, ConditionValue,
        PolicyDimension, PolicyScope, RateLimitPolicy,
    },
    resource::ResourceEntry,
    snapshot::ResourceTable,
};
use arc_swap::ArcSwapOption;

type Entry = Arc<ResourceEntry<RateLimitPolicy>>;

pub(crate) struct PolicyIndex {
    generation: u64,
    entries: Vec<Entry>,
    by_value: HashMap<PolicyDimension, HashMap<String, Vec<usize>>>,
    fallback: Vec<usize>,
}

impl PolicyIndex {
    fn build(table: &ResourceTable<RateLimitPolicy>) -> Self {
        let mut index = Self {
            generation: table.generation(),
            entries: table.entries(),
            by_value: HashMap::new(),
            fallback: Vec::new(),
        };
        for (position, entry) in index.entries.iter().enumerate() {
            if let Some((dimension, values)) = selector(&entry.value) {
                let by_value = index.by_value.entry(dimension).or_default();
                for value in values {
                    by_value.entry(value).or_default().push(position);
                }
            } else {
                index.fallback.push(position);
            }
        }
        index
    }

    /// A superset of matching policies. Full conditions, schedules and the
    /// request/target reservation phase still decide whether each one applies.
    /// Model selectors include both dispatched target and caller-addressed parent.
    pub(crate) fn candidates(&self, input: &ConditionInput<'_>) -> impl Iterator<Item = &Entry> {
        let mut positions = self.fallback.clone();
        for (dimension, by_value) in &self.by_value {
            let parent = match dimension {
                PolicyDimension::Model => input.routing_parent_model,
                PolicyDimension::ModelName => input.routing_parent_model_name,
                _ => None,
            };
            for value in [input.get(dimension), parent].into_iter().flatten() {
                if let Some(matches) = by_value.get(value) {
                    positions.extend_from_slice(matches);
                }
            }
        }
        // Preserve the snapshot's policy order and reserve a row only once
        // when both model identities (or repeated set values) select it.
        positions.sort_unstable();
        positions.dedup();
        positions
            .into_iter()
            .map(|position| &self.entries[position])
