//! `Budget` and `BudgetPolicy` — the spend caps the control plane enforces
//! through the gateway.
//!
//! The control plane owns the spend counters. It writes one `budgets`
//! document per hard-stop budget that applies in the environment, and
//! marks the document `exhausted` once spend reaches the limit; the gateway
//! decides every request locally from those documents and never asks the
//! control plane per request. `budget_policy` is the environment's
//! singleton that says what the gateway does while it cannot deliver usage
//! to the control plane — the only input those counters have.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::resource::Resource;

/// A hard-stop spend cap that applies in this environment, and whether it
/// is currently exhausted.
///
/// The document's id is the budget's id. Only hard-stop budgets are
/// present: a budget that only warns never blocks a request, so it has no
/// document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Budget {
    /// What the budget caps.
    ///
    /// - `org`, `environment`: every API key in this environment.
    /// - `api_key`: the API key whose id is `scope_ref`.
    /// - `member`: every API key whose `user_id` is `scope_ref`.
    /// - `team`: every API key whose `team_id` is `scope_ref`.
    /// - `team_member`: every API key whose `team_id` is `scope_ref` and that
    ///   also names a member; each member is capped separately.
    /// - `tag`: every API key whose effective value for `tag.key` is
    ///   `tag.value`.
    /// - `provider_key`: every upstream call made with the provider key whose
    ///   id is `scope_ref`.
    pub scope: BudgetScope,

    /// Id of the capped resource. Present for every scope except `tag`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_ref: Option<String>,

    /// The capped tag. Present only for scope `tag`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<BudgetTag>,

    /// Accounting period. Periods follow the UTC calendar: a day starts at
    /// 00:00 UTC, a week on Monday at 00:00 UTC, and a month on the 1st at
    /// 00:00 UTC.
    pub period: BudgetPeriod,

    /// Set while the budget is exhausted for everything it applies to.
    /// For scope `team_member` it applies to every member of the team.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exhausted: Option<BudgetExhausted>,

    /// Members of the team who have exhausted their own share of a
    /// `team_member` budget, keyed by member id. Read only for scope
    /// `team_member`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub exhausted_members: BTreeMap<String, BudgetMemberExhausted>,

    /// Set by the loader from the key's id segment. Not part of the wire
    /// shape.
    #[serde(skip)]
    pub(crate) runtime_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BudgetScope {
    Org,
    Environment,
    ApiKey,
    Member,
    Team,
    TeamMember,
    Tag,
    ProviderKey,
}

impl BudgetScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Org => "org",
            Self::Environment => "environment",
            Self::ApiKey => "api_key",
            Self::Member => "member",
            Self::Team => "team",
            Self::TeamMember => "team_member",
            Self::Tag => "tag",
            Self::ProviderKey => "provider_key",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BudgetTag {
    /// Tag key.
    pub key: String,
    /// Tag value.
    pub value: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
