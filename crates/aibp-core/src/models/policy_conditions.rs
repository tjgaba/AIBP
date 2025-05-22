//! Conditional-form vocabulary for [`RateLimitPolicy`]: the condition
//! node tree a policy matches requests with, and the dimensions its
//! counters bucket on (AIBP-Cloud#892).
//!
//! The tree is the Rust equivalent of
//! [lua-resty-expr](https://github.com/api7/lua-resty-expr): a node is
//! either a leaf `{dimension, operator, negate?, value}` (`negate` = the
//! `!` operator prefix) or a group `{logic: and|or, negate?, children}`
//! (`negate` = `!AND`/`!OR`). A node list combines as an implicit AND —
//! the same convention as an APISIX route `vars` array.
//!
//! Operator tokens mirror lua-resty-expr verbatim. Which operators a
//! dimension admits is a **validation** concern
//! ([`validate_condition_nodes`]): identity dimensions carry opaque
//! UUIDs, so only equality/set operators make sense; string dimensions
//! additionally admit the regex operators. `has`, the numeric
//! comparisons and `ipmatch` are part of the wire vocabulary so future
//! array/numeric/IP dimensions need no protocol change, but no v1
//! dimension admits them yet.
//!
//! Evaluation semantics ([`eval_condition_nodes`]):
//! - a leaf whose dimension the request does not carry is `false`, even
//!   under `negate` — a request missing the dimension belongs to
//!   neither the set nor its complement; OR siblings can still match;
//!   note this guarantee is leaf-level only: a **negated group** over
//!   model-property leaves evaluates `true` on model-less requests
//!   (children all false → `!OR`/`!AND` flips it), exactly like
//!   lua-resty-expr — "everything except gpt-4" written as `!(...)`
//!   deliberately includes MCP/A2A traffic;
//! - groups short-circuit (AND on the first false child, OR on the
//!   first true child);
//! - the model dimensions (`model` / `model_name`) evaluate against a
//!   PAIR on a routing/ensemble/semantic dispatch: the dispatched
//!   target and the caller-addressed parent entry (AIBP-Cloud#1267).
//!   Positive operators are raw-true when EITHER identity satisfies
//!   them (∃); `~=` is raw-true only when BOTH differ (∀ — the two
//!   identities are distinct strings, so an ∃ reading would be
//!   vacuously true on every routed request), preserving `a ~= b` ≡
//!   `!(a == b)`. `negate` flips the combined result, so `!(model in
//!   [group])` excludes every request addressed to the group instead
//!   of matching all of them;
//! - regexes are compiled once per distinct pattern into a process-wide
//!   cache. Load-time validation guarantees compilability, so a cache
//!   miss at evaluation time never fails in practice; a pattern that
//!   somehow does not compile evaluates to `false`.
//!
//! [`RateLimitPolicy`]: super::rate_limit_policy::RateLimitPolicy

use std::sync::Arc;

use dashmap::DashMap;
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};

use super::tags::{is_valid_tag_key, Tags, TAG_KEY_PATTERN};

/// Maximum group-nesting depth of a condition tree (top-level nodes are
/// depth 1). Mirrored by cp-api validation and the dashboard builder.
pub const MAX_CONDITION_DEPTH: usize = 3;
/// Maximum total leaf count of a condition tree.
pub const MAX_CONDITION_LEAVES: usize = 16;
/// Maximum values in one `in` list.
pub const MAX_CONDITION_VALUES: usize = 64;
/// Maximum length of one regex pattern (`~~`/`~*`).
pub const MAX_CONDITION_REGEX_LEN: usize = 256;

/// Request dimension a condition leaf matches on: one of the fixed
/// dimensions, or `tag:<key>` for a cost-attribution tag.
///
/// Serialized as its name (`team`, `model_name`, `tag:department`, …); the
/// schema is written by hand in [`PolicyDimension::json_schema`] because
/// `schemars` cannot render the pattern branch beside the fixed names.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PolicyDimension {
    /// `ApiKey.team_id` (UUID).
    Team,
    /// `ApiKey.user_id` (UUID).
    Member,
    /// Authenticated api_key entry id (UUID).
    ApiKey,
    /// Model entry id (UUID). Matches the dispatched model; on a
    /// Model-Group / semantic-router / ensemble dispatch it also
    /// matches the requested parent entry, so a group's own id selects
    /// every request addressed to that group.
    Model,
    /// Model display name — the string dimension for regex/prefix
    /// matching ("every gpt-4-family alias"). Matches the dispatched
    /// model's name, and on a virtual-parent dispatch also the
    /// requested parent's name.
    ModelName,
    /// Dispatched model's `provider` (models.dev catalog id).
    Provider,
    /// `tag:<key>`: the request's effective value of a cost-attribution
    /// tag ([`crate::models::KeyOwnerNames::effective_tags`]). Holds the
    /// key, already checked against [`TAG_KEY_PATTERN`].
    Tag(String),
}

/// The wire prefix of the tag dimension, shared by both dimension enums.
const TAG_PREFIX: &str = "tag:";

/// Parse `tag:<key>`, `None` when `name` is not a well-formed tag
/// dimension.
fn parse_tag_dimension(name: &str) -> Option<String> {
    name.strip_prefix(TAG_PREFIX)
        .filter(|key| is_valid_tag_key(key))
        .map(str::to_owned)
}

/// The `tag:<key>` branch of both dimension schemas.
fn tag_dimension_pattern() -> String {
    format!("^{TAG_PREFIX}{}", &TAG_KEY_PATTERN[1..])
}

impl PolicyDimension {
    /// The wire name: a fixed name, or `tag:<key>`.
    pub fn name(&self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Team => "team".into(),
            Self::Member => "member".into(),
            Self::ApiKey => "api_key".into(),
            Self::Model => "model".into(),
            Self::ModelName => "model_name".into(),
            Self::Provider => "provider".into(),
            Self::Tag(key) => format!("{TAG_PREFIX}{key}").into(),
        }
    }

    /// Identity dimensions carry opaque ids: only equality/set
    /// operators are meaningful. String dimensions — `tag:` among them —
    /// additionally admit the regex operators.
    fn is_identity(&self) -> bool {
        matches!(self, Self::Team | Self::Member | Self::ApiKey | Self::Model)
    }

    /// Whether the dimension names a property of the dispatched model
    /// (vs. the caller identity). Decides the reservation point: the
    /// quota gate evaluates model-property policies where the concrete
    /// model is known (per routing target), see `aibp-proxy::quota`.
    pub fn is_model_property(&self) -> bool {
        matches!(self, Self::Model | Self::ModelName | Self::Provider)
    }
}

impl std::str::FromStr for PolicyDimension {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Ok(match name {
            "team" => Self::Team,
            "member" => Self::Member,
            "api_key" => Self::ApiKey,
            "model" => Self::Model,
            "model_name" => Self::ModelName,
            "provider" => Self::Provider,
            other => parse_tag_dimension(other)
                .map(Self::Tag)
                .ok_or_else(|| format!("unknown condition dimension `{other}`"))?,
        })
    }
}

impl std::fmt::Display for PolicyDimension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name())
    }
}

impl Serialize for PolicyDimension {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.name())
    }
}

impl<'de> Deserialize<'de> for PolicyDimension {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        name.parse().map_err(serde::de::Error::custom)
    }
}

impl schemars::JsonSchema for PolicyDimension {
    fn schema_name() -> String {
        "PolicyDimension".into()
    }

    fn json_schema(_: &mut schemars::gen::SchemaGenerator) -> schemars::schema::Schema {
        let fixed = |name: &str, description: &str| serde_json::json!({ "type": "string", "enum": [name], "description": description });
        serde_json::from_value(serde_json::json!({
            "description": "Request dimension a condition leaf matches on.",
            "oneOf": [
                fixed("team", "`ApiKey.team_id` (UUID)."),
                fixed("member", "`ApiKey.user_id` (UUID)."),
                fixed("api_key", "Authenticated api_key entry id (UUID)."),
                fixed(
                    "model",
                    "Model entry id (UUID). Matches the dispatched model; on a Model-Group / \
                     semantic-router / ensemble dispatch it also matches the requested parent \
                     entry, so a group's own id selects every request addressed to that group.",
                ),
                fixed(
                    "model_name",
                    "Model display name — the string dimension for regex/prefix matching \
                     (\"every gpt-4-family alias\"). Matches the dispatched model's name, and on \
                     a virtual-parent dispatch also the requested parent's name.",
                ),
                fixed("provider", "Dispatched model's `provider` (models.dev catalog id)."),
                {
                    "type": "string",
                    "pattern": tag_dimension_pattern(),
                    "description": "`tag:<key>` — the request's effective value of the \
                        cost-attribution tag `<key>`: the API key's own `tags[<key>]`, else that \
                        of the team its `team_id` names, else that of the member its `user_id` \
                        names. A string dimension: it admits `==`, `~=`, `in`, `~~` and `~*`. A \
                        request with no value for the key matches neither the condition nor its \
                        negation, exactly like `team` on a key that belongs to no team.",
                },
            ],
        }))
        .expect("PolicyDimension schema is a valid schema")
    }
}

/// Dimension a policy's counters split on (`group_by`). The subset of
/// [`PolicyDimension`] with a stable per-request value to key a bucket
/// segment on — `model_name` is excluded (it duplicates `model` as a
/// bucket identity, less precisely).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GroupByDimension {
    Team,
    Member,
    ApiKey,
    Model,
    Provider,
    /// `tag:<key>`: one counter per effective value of the tag.
    Tag(String),
}

impl GroupByDimension {
    /// The wire name: a fixed name, or `tag:<key>`.
    pub fn name(&self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Team => "team".into(),
            Self::Member => "member".into(),
            Self::ApiKey => "api_key".into(),
            Self::Model => "model".into(),
            Self::Provider => "provider".into(),
            Self::Tag(key) => format!("{TAG_PREFIX}{key}").into(),
        }
    }

    /// Canonical bucket-segment order. Bucket keys append `group_by`
    /// segments in this order regardless of the row's declared order,
    /// so `[team, model]` and `[model, team]` address the same bucket:
    /// `team`, `member`, `api_key`, `model`, `provider`, then the `tag:`
    /// dimensions by key.
    pub fn canonical_rank(&self) -> (u8, &str) {
        match self {
            Self::Team => (0, ""),
            Self::Member => (1, ""),
            Self::ApiKey => (2, ""),
            Self::Model => (3, ""),
            Self::Provider => (4, ""),
            Self::Tag(key) => (5, key.as_str()),
        }
    }
}

impl std::str::FromStr for GroupByDimension {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Ok(match name {
            "team" => Self::Team,
            "member" => Self::Member,
            "api_key" => Self::ApiKey,
            "model" => Self::Model,
            "provider" => Self::Provider,
            other => parse_tag_dimension(other)
                .map(Self::Tag)
                .ok_or_else(|| format!("unknown group_by dimension `{other}`"))?,
        })
    }
}

impl std::fmt::Display for GroupByDimension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name())
    }
}

impl Serialize for GroupByDimension {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.name())
    }
}

impl<'de> Deserialize<'de> for GroupByDimension {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        name.parse().map_err(serde::de::Error::custom)
    }
}

impl schemars::JsonSchema for GroupByDimension {
    fn schema_name() -> String {
        "GroupByDimension".into()
    }

    fn json_schema(_: &mut schemars::gen::SchemaGenerator) -> schemars::schema::Schema {
        serde_json::from_value(serde_json::json!({
