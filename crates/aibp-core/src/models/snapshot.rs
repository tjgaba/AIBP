//! The concrete snapshot shape for aibp — one table per entity kind.
//!
//! The etcd watch supervisor builds a fresh [`AibpSnapshot`] on every
//! coherent rebuild (compaction, initial load) and atomically swaps it into
//! a [`SnapshotHandle<AibpSnapshot>`]. The data plane only sees the handle.

use super::a2a_agent::A2aAgent;
use super::apikey::ApiKey;
use super::budget::{Budget, BudgetPolicy};
use super::cache_policy::CachePolicy;
use super::claim_mapping::ClaimMapping;
use super::guardrail::{Guardrail, GuardrailAttachment};
use super::mcp_auth_settings::McpAuthSettings;
use super::mcp_policy::McpPolicy;
use super::mcp_server::McpServer;
use super::model::Model;
use super::observability_exporter::ObservabilityExporter;
use super::oidc_provider::OidcProvider;
use super::passthrough_route::PassthroughRoute;
use super::pricing::Pricing;
use super::provider_key::ProviderKey;
use super::rate_limit_policy::RateLimitPolicy;
use super::team::Team;
use super::user::User;
use crate::resource::ResourceEntry;
use crate::snapshot::ResourceTable;
use std::sync::Arc;

/// Composite of every typed [`ResourceTable`] the gateway reads on the hot
/// path. Cheap to construct empty; populated by the loader.
#[derive(Debug, Default, Clone)]
pub struct AibpSnapshot {
    pub models: ResourceTable<Model>,
    pub apikeys: ResourceTable<ApiKey>,
    pub provider_keys: ResourceTable<ProviderKey>,
    pub guardrails: ResourceTable<Guardrail>,
    /// Attachment rows: `/aibp/<env>/guardrail_attachments/<uuid>`.
    /// Each row binds a guardrail definition to a scope (env / model /
    /// mcp_server / api_key / team). `GuardrailIndex::build_from_snapshot` consumes
    /// both this table and `guardrails` to build the per-request resolver.
    pub guardrail_attachments: ResourceTable<GuardrailAttachment>,
    /// Per-env cache policies. Stage 2 honors only the existence of an
    /// enabled row to gate the cache; Stage 3 will parse `applies_to`
    /// + per-policy `ttl_seconds`. See `aibp-core::CachePolicy`.
    pub cache_policies: ResourceTable<CachePolicy>,
    /// Per-env observability exporters. Each enabled row receives a
    /// fan-out POST per chat completion (see `aibp-obs::OtlpHttpFanOut`).
    pub observability_exporters: ResourceTable<ObservabilityExporter>,
    pub rate_limit_policies: ResourceTable<RateLimitPolicy>,
    /// Registered upstream MCP servers: `/aibp/<env>/mcp_servers/<uuid>`. The
    /// MCP gateway endpoint aggregates each enabled server's tools and routes
    /// tool calls back to the owning server.
    pub mcp_servers: ResourceTable<McpServer>,
    /// MCP access policies: `/aibp/<env>/mcp_policies/<uuid>`. Environment-
    /// default and team-scoped rows the MCP gateway endpoint combines with
    /// each caller key's `mcp_access` block into the per-request tool ACL.
    pub mcp_policies: ResourceTable<McpPolicy>,
    /// Registered upstream A2A agents: `/aibp/<env>/a2a_agents/<uuid>`. The
    /// A2A gateway endpoint fronts each enabled agent, forwarding JSON-RPC
    /// requests to it and serving its card with URLs rewritten to the gateway.
    pub a2a_agents: ResourceTable<A2aAgent>,
    /// Trusted external identity providers for inbound JWT authentication:
    /// `/aibp/<env>/oidc_providers/<uuid>`. The proxy auth path matches a
    /// JWT bearer's `iss` against these rows and, on success, binds the
    /// request to the API key whose `jwt_subject` equals the token's
    /// identity claim.
    pub oidc_providers: ResourceTable<OidcProvider>,
    /// Claim-mapping rules: `/aibp/<env>/claim_mappings/<uuid>`. When a
    /// verified JWT's subject binds to no API key directly, the enabled
    /// rules for the matched trust provider are evaluated in priority
    /// order and the first match selects the key the request runs as.
    pub claim_mappings: ResourceTable<ClaimMapping>,
    /// Explicit passthrough bindings: `/aibp/<env>/passthrough_routes/<uuid>`.
    /// Each row maps a gateway entry (path prefix and/or inbound `Host`) to
    /// one upstream target with its own auth and credential handling; the
    /// proxy matches them after the typed routes (path) or before them
    /// (foreign `Host`).
    pub passthrough_routes: ResourceTable<PassthroughRoute>,
    /// The environment's inbound MCP OAuth discovery identity:
    /// `/aibp/<env>/mcp_auth_settings/<env-uuid>` — a singleton row
    /// (cp-api keys it by the environment id). Together with at least
    /// one enabled `oidc_providers` row it activates the `/mcp`
    /// RFC 9728 discovery surface (AIBP-Cloud#1143).
    pub mcp_auth_settings: ResourceTable<McpAuthSettings>,
    /// The environment's own pricing documents:
    /// `/aibp/<env>/pricing/<uuid>`. Indexed by `key`, and consulted
    /// before [`AibpSnapshot::global_pricing`] so an organization can
    /// override a catalog price.
    pub pricing: ResourceTable<Pricing>,
    /// The shared pricing catalog: `/aibp/global/pricing/<uuid>` — the
