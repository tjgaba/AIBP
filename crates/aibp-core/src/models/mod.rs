//! Typed entities persisted in etcd and loaded into the gateway snapshot.
//!
//! Each entity is paired with a JSON Schema (spec §3) compiled once at
//! startup and reused on both the declarative write paths and the
//! watch read path.
//!
//! Entities landing across the live PR series:
//! - [`Model`] — routing target (§3)
//! - [`ApiKey`] — caller credential (§3)
//! - [`RateLimit`] — shared rate-limit config (§3.4 / §8)
//! - [`Routing`] — virtual-router strategy + targets (§3.5, PR #17)
//! - [`ProviderKey`] — managed upstream secret (§3.6)
//!
//! [`Team`] and [`User`] carry only the display names telemetry labels
//! resolve from an API key's `team_id` / `user_id`; team membership and
//! limits stay owned by the control plane.

pub mod a2a_agent;
pub mod apikey;
pub mod budget;
pub mod cache_policy;
pub mod claim_mapping;
pub mod embedding;
pub mod ensemble;
pub mod guardrail;
pub mod mcp_auth_settings;
pub mod mcp_policy;
pub mod mcp_ref;
pub mod mcp_server;
pub mod model;
pub mod model_ref;
pub mod observability_exporter;
pub mod oidc_provider;
pub mod passthrough_route;
pub mod policy_conditions;
pub mod pricing;
pub mod provider_key;
pub mod rate_limit;
pub mod rate_limit_policy;
pub mod routing;
pub mod schema;
pub mod semantic;
pub mod snapshot;
pub mod tags;
pub mod team;
pub mod user;

pub use a2a_agent::{A2aAgent, A2aAuthType, A2aProtocolVersion};
pub use apikey::{ApiKey, McpServerLimit};
pub use budget::{
    Budget, BudgetExhausted, BudgetFailMode, BudgetMemberExhausted, BudgetPeriod, BudgetPolicy,
    BudgetReason, BudgetScope, BudgetTag,
};
pub use cache_policy::{AppliesTo, CacheBackend, CachePolicy, CacheScope, SemanticCacheConfig};
pub use claim_mapping::{ClaimMapping, ClaimMatch, ClaimMatchOp, ClaimResolve};
pub use embedding::EmbeddingConfig;
pub use ensemble::{EnsembleConfig, Judge, PanelMember};
