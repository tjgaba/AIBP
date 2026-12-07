//! `CachePolicy` entity — per-env prompt-response cache rules. The
//! control plane (cp-api) writes these to etcd at
//! `/aibp/<env>/cache_policies/<uuid>`; the DP loads them on watch
//! and `aibp-proxy::cache_gate` consults them on every chat request.
//!
//! Backends supported: `memory` + `redis` — the *storage* dimension.
//! Matching is layered: every policy does exact-fingerprint matching,
//! and a policy that carries a [`SemanticCacheConfig`] additionally
//! matches by embedding similarity when the exact layer misses.
//!
//! See `crates/aibp-cache` for the cache backend itself; this module
//! is the wire shape only.

use serde::{Deserialize, Serialize};

use crate::resource::Resource;

/// Cache backend choice for requests matched by a cache policy. `redis` requires `cache.redis`. Otherwise matching requests are not cached.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CacheBackend {
    #[default]
    Memory,
    Redis,
}

/// Sharing boundary for cache entries created under a policy. Applies to
/// both matching layers: an entry written in one scope bucket is never
/// served to a request in another.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CacheScope {
    /// Entries are private to the API key that created them. The safe
    /// default: one caller's answers are never replayed to another.
    #[default]
    ApiKey,
    /// Entries are shared by every API key in the environment. Pick this
    /// for shared-knowledge traffic (FAQ, documentation Q&A) where
    /// cross-caller reuse is the point.
    Env,
}

/// Embedding-similarity matching for a cache policy. When present, a
/// request that misses the exact layer is embedded and compared against
/// stored entries; the nearest entry at or above `threshold` cosine
/// similarity is served. Only requests whose messages are entirely text
/// participate — requests containing images or audio never match by
/// similarity.
///
/// On `backend: redis`, similarity matching requires a Redis server
/// with vector search (Redis 8 or later, or the search module) in
/// `single` or `sentinel` mode; without it — or in `cluster` mode —
/// the policy keeps serving exact matches only and a warning is
/// logged.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct SemanticCacheConfig {
    /// Name of the `embedding` model used to embed requests. The model
    /// must exist in the same environment and carry an `embedding`
    /// block; its `dimensions` value fixes the vector size for this
    /// policy's entries. Read only when `embedding_model_id` is absent.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    #[schemars(length(min = 1))]
    pub embedding_model: String,

    /// Resource id of the `embedding` model used to embed requests.
    /// Present, it is authoritative and `embedding_model` is ignored: the
    /// id is resolved against the models in the current configuration, so
    /// renaming that model keeps this policy pointing at it with no edit
    /// to this document. An id resolving to no model leaves similarity
    /// matching off for the policy, exactly as an `embedding_model` naming
    /// no model does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub embedding_model_id: Option<String>,

    /// Minimum cosine similarity for a stored entry to be served, in
    /// `[0, 1]`. Higher is stricter. Values below `0.9` noticeably
    /// increase wrong-answer risk for most embedding models.
    #[schemars(range(min = 0.0, max = 1.0))]
    pub threshold: f32,

    /// Upper bound on stored entries for this policy on the `memory`
    /// backend; the oldest entry is evicted first. Shared backends
    /// bound growth by TTL instead and ignore this value. The ceiling
    /// keeps the per-request similarity scan and the per-policy vector
    /// memory bounded; workloads needing more entries belong on a
    /// shared backend.
    #[serde(default = "default_semantic_max_entries")]
    #[schemars(range(min = 1, max = 10000))]
    pub max_entries: u32,

    /// Per-call deadline for the embedding request in milliseconds.
    /// `0` or absent disables the embedding-specific deadline. On
    /// timeout the request proceeds to the upstream uncached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_timeout_ms: Option<u64>,
}

impl SemanticCacheConfig {
    /// Per-call embedding deadline. Folds the `0`/absent sentinel into
    /// `None` so callers can apply it unconditionally.
    pub fn embedding_timeout(&self) -> Option<std::time::Duration> {
        self.embedding_timeout_ms
            .filter(|&ms| ms > 0)
            .map(std::time::Duration::from_millis)
    }
}

fn default_semantic_max_entries() -> u32 {
    1000
}

/// A prompt-response cache rule. Requests covered by an enabled policy
/// are served from cache when an identical request was answered before
/// (exact matching), and — when `semantic` is configured — when a
/// sufficiently similar request was.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct CachePolicy {
    /// Operator-facing name that surfaces in metric labels and cache headers.
    #[schemars(length(min = 1, max = 120))]
    pub name: String,

    /// When false, the cache gate skips this policy. Allows operators
    /// to stage a rule before enabling it.
    #[serde(default = "default_enabled")]
    pub enabled: bool,

    /// Cache backend used for matching requests.
    #[serde(default)]
    pub backend: CacheBackend,

    /// Cache entry TTL in seconds.
    #[serde(default = "default_ttl_seconds")]
    #[schemars(range(min = 1, max = 604800))]
    pub ttl_seconds: u32,

    /// Free-form scope. Supports `"all"`, `"model:<name>"`, and
    /// `"api_key:<id>"`. Read only when `applies_to_model_id` is absent.
    /// See `parsed_applies_to`.
    #[serde(default = "default_applies_to")]
    #[schemars(length(min = 1, max = 255))]
    pub applies_to: String,

    /// Scopes the policy to one model, named by resource id. Present, it
    /// is authoritative and `applies_to` is ignored entirely — the policy
    /// applies to the model this id resolves to and to nothing else. The
    /// id is resolved against the models in the current configuration, so
    /// renaming that model keeps the policy scoped to it with no edit to
    /// this document. An id resolving to no model makes the policy match
