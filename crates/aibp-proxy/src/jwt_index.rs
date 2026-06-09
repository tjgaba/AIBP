use std::{collections::HashMap, sync::Arc};

use aibp_core::{resource::ResourceEntry, snapshot::ResourceTable, ApiKey};
use arc_swap::ArcSwapOption;

type Entry = Arc<ResourceEntry<ApiKey>>;

struct Bindings {
    generation: u64,
    // A present None marks an ambiguous binding, including disabled keys.
    // Keep ids so this cache cannot retain retired API-key objects.
    by_provider: HashMap<String, HashMap<String, Option<String>>>,
}

impl Bindings {
    fn build(table: &ResourceTable<ApiKey>) -> Self {
        let mut by_provider: HashMap<String, HashMap<String, Option<String>>> = HashMap::new();
        for entry in table
            .matching_entries(|e| e.value.jwt_provider.is_some() && e.value.jwt_subject.is_some())
        {
            let provider = entry.value.jwt_provider.as_ref().unwrap().clone();
            let subject = entry.value.jwt_subject.as_ref().unwrap().clone();
            by_provider
                .entry(provider)
                .or_default()
                .entry(subject)
                .and_modify(|binding| *binding = None)
                .or_insert(Some(entry.id.clone()));
        }
        Self {
            generation: table.generation(),
            by_provider,
        }
    }
}

#[derive(Default)]
pub(crate) struct LiveJwtBindings {
    cached: ArcSwapOption<Bindings>,
}

impl LiveJwtBindings {
    fn for_table(&self, table: &ResourceTable<ApiKey>) -> Arc<Bindings> {
        if let Some(index) = self.cached.load_full() {
            if index.generation == table.generation() {
                return index;
            }
        }
        let index = Arc::new(Bindings::build(table));
        self.cached.store(Some(Arc::clone(&index)));
        index
    }

    pub(crate) fn resolve(
        &self,
        table: &ResourceTable<ApiKey>,
        provider: &str,
        subject: &str,
    ) -> (Option<Entry>, bool) {
        let index = self.for_table(table);
        match index
            .by_provider
            .get(provider)
            .and_then(|subjects| subjects.get(subject))
        {
            None => (None, false),
            Some(None) => (None, true),
            Some(Some(id)) => (table.get_by_id(id), false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aibp_core::AibpSnapshot;
