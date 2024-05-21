//! Budget enforcement from the `budgets` documents the control plane pushes.
//!
//! The control plane owns the spend counters and marks a budget document
//! `exhausted` once its limit is reached; every decision here is local, so a
//! request never waits on the control plane and an outage cannot turn into
//! blanket rejections. An exhausted mark names the period it was set in and
//! stops applying at the next period boundary on its own, so a block lifts on
//! time even while the control plane is unreachable.
//!
//! Two kinds of target:
//!
//! - **Key-level** scopes (everything except `provider_key`) are judged once
//!   per request against the authenticated key, by [`BudgetGate::key_verdict`].
//! - **`provider_key`** budgets cap one upstream credential, so they are judged
//!   per candidate upstream by [`BudgetGate::provider_key_verdict`]: an
//!   exhausted candidate is skipped like one outside its client-IP allowlist,
//!   and a request that has no candidate left is rejected.
//!
//! Under `budget_policy.fail_mode: closed`, once usage delivery to the control
//! plane has failed for `closed_grace_seconds` the gateway can no longer trust
//! that a budget it sees as not exhausted really is not, so everything a
//! budget applies to is answered `503 budget_unverified` (or skipped, for a
//! provider key) instead.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use aibp_core::models::{Budget, BudgetFailMode, BudgetPeriod, BudgetScope};
use aibp_core::resource::ResourceEntry;
use aibp_core::snapshot::ResourceTable;
use aibp_core::AibpSnapshot;
use arc_swap::ArcSwapOption;
use chrono::{DateTime, Datelike, NaiveTime, Utc};

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;

type Entry = Arc<ResourceEntry<Budget>>;

/// Customer-facing detail for a budget denial, lifted into the 429 `error`
/// block so a programmatic client can see which budget tripped (`scope` /
/// `scope_ref`) and by how much (`limit_usd` / `spent_usd`), not just the
/// human `message`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BudgetReason {
    pub message: String,
    pub scope: Option<String>,
    pub scope_ref: Option<String>,
    pub limit_usd: Option<String>,
    pub spent_usd: Option<String>,
    /// Feeds `aibp_budget_remaining_usd`; not part of the response body.
    pub remaining_usd: Option<String>,
    pub period: Option<String>,
    pub period_resets_at: Option<String>,
    pub retry_after_seconds: Option<u64>,
}

impl BudgetReason {
    #[cfg(test)]
    pub(crate) fn message_only(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            ..Default::default()
        }
    }

    fn gauges(&self) -> aibp_obs::BudgetGauges {
        let amount = |v: &Option<String>| v.as_deref().and_then(|s| s.parse::<f64>().ok());
        aibp_obs::BudgetGauges {
            limit_usd: amount(&self.limit_usd),
            spent_usd: amount(&self.spent_usd),
            remaining_usd: amount(&self.remaining_usd),
            reset_seconds: self.retry_after_seconds,
        }
    }
}

/// The budget documents, indexed by what each one is matched against.
/// Rebuilt only when the `budgets` table changes.
pub(crate) struct BudgetIndex {
    generation: u64,
    /// `org` and `environment`: every key.
    everyone: Vec<Entry>,
    api_key: HashMap<String, Vec<Entry>>,
    member: HashMap<String, Vec<Entry>>,
    team: HashMap<String, Vec<Entry>>,
    team_member: HashMap<String, Vec<Entry>>,
    /// Keyed by tag key; the value is compared per request.
    tag: HashMap<String, Vec<Entry>>,
    provider_key: HashMap<String, Vec<Entry>>,
}

impl BudgetIndex {
    fn build(table: &ResourceTable<Budget>) -> Self {
        let mut index = Self {
            generation: table.generation(),
            everyone: Vec::new(),
            api_key: HashMap::new(),
            member: HashMap::new(),
            team: HashMap::new(),
            team_member: HashMap::new(),
            tag: HashMap::new(),
            provider_key: HashMap::new(),
        };
        let mut entries = table.entries();
        // Deterministic order, so ties between equally specific budgets
        // resolve the same way on every request.
        entries.sort_by(|a, b| a.id.cmp(&b.id));
        for entry in entries {
            let budget = &entry.value;
            let by_ref = match budget.scope {
                BudgetScope::Org | BudgetScope::Environment => {
                    index.everyone.push(entry);
                    continue;
                }
                BudgetScope::Tag => {
                    if let Some(tag) = &budget.tag {
                        index.tag.entry(tag.key.clone()).or_default().push(entry);
                    }
                    continue;
                }
                BudgetScope::ApiKey => &mut index.api_key,
                BudgetScope::Member => &mut index.member,
                BudgetScope::Team => &mut index.team,
                BudgetScope::TeamMember => &mut index.team_member,
                BudgetScope::ProviderKey => &mut index.provider_key,
            };
            if let Some(scope_ref) = &budget.scope_ref {
                by_ref.entry(scope_ref.clone()).or_default().push(entry);
            }
        }
        index
    }

    /// The key-level budgets that apply to `auth`'s key.
    fn applicable<'a>(&'a self, auth: &'a AuthenticatedKey) -> impl Iterator<Item = &'a Entry> {
        let key = &auth.entry.value;
        let by = |map: &'a HashMap<String, Vec<Entry>>, id: Option<&str>| {
            id.and_then(|id| map.get(id))
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
        };
        let team_member = match (key.team_id.as_deref(), key.user_id.as_deref()) {
            (Some(team), Some(_)) => Some(team),
            _ => None,
        };
        let tags = auth.tags.iter().flat_map(move |(k, v)| {
            self.tag
                .get(k)
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .filter(move |e| e.value.tag.as_ref().is_some_and(|t| t.value == *v))
        });
        self.everyone
            .iter()
            .chain(by(&self.api_key, Some(auth.entry.id.as_str())))
            .chain(by(&self.member, key.user_id.as_deref()))
            .chain(by(&self.team, key.team_id.as_deref()))
            .chain(by(&self.team_member, team_member))
            .chain(tags)
    }
}

#[derive(Default)]
pub(crate) struct LiveBudgetIndex {
    cached: ArcSwapOption<BudgetIndex>,
}
