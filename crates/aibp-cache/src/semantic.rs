//! Semantic (embedding-similarity) storage — the L2 matching layer.
//!
//! Entries live *beside* the exact cache, not inside it: the [`Cache`]
//! trait is keyed by an opaque fingerprint string, while a semantic
//! lookup needs the candidate scope, the request embedding, and a
//! similarity threshold. The proxy consults the exact layer first and
//! only reaches for [`SemanticCacheStore`] on an exact miss.
//!
//! Scoping mirrors the exact key: candidates are pre-filtered by
//! `scope_fp` ([`crate::CacheKey::scope_fingerprint`] — model, sampling
//! params, extras, policy, generation, caller scope) so only the
//! *messages* are ever fuzzy. Purge works generationally: entries are
//! stored under the policy's `purge_generation`, and a bumped
//! generation makes every earlier entry unreachable.
//!
//! [`MemorySemanticCache`] is the in-process implementation (`backend:
//! memory`): per-policy entry lists scanned with brute-force cosine
//! under a map-shard read guard. The `max_entries` schema cap (10 000)
//! bounds the scan at ~15M f32 ops ≈ low-ms worst case and ~60 MB of
//! vectors per policy at 1536 dims; the 1000 default is microseconds.
//! Workloads beyond that belong on the shared (redis vector) backend.
//! Like the exact memory backend, it is per-instance — replicas do not
//! share entries.

use aibp_core::best_similarity_by;
use aibp_gateway::ChatResponse;
use async_trait::async_trait;
use dashmap::DashMap;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::cache::CacheError;

/// A semantic lookup match: the stored response plus how similar the
/// stored request was to the incoming one (cosine, `[0, 1]`-ish).
#[derive(Debug, Clone)]
pub struct SemanticHit {
    pub response: ChatResponse,
    pub similarity: f32,
    /// When the matched entry expires. Callers that copy the response
    /// into another layer (the exact-layer backfill) must cap that
    /// copy's TTL to this deadline, so a near-expiry entry cannot be
    /// granted a fresh full lifetime on every similar request.
    pub expires_at: Instant,
}

/// Storage seam for the semantic layer. Implementations must treat
/// `(policy_id, generation, scope_fp)` as the candidate partition:
/// lookups only ever compare against entries stored under the same
/// triple.
#[async_trait]
pub trait SemanticCacheStore: Send + Sync + 'static {
    /// Nearest stored entry in the partition with cosine similarity
    /// `>= threshold`, or `None`. A similarity of exactly `0.0` never
    /// matches regardless of threshold: `0.0` is also the fold value
    /// for degenerate comparisons (dimension mismatch, zero vector),
    /// and a `threshold: 0.0` policy must not turn those into hits.
    async fn lookup(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        embedding: &[f32],
        threshold: f32,
    ) -> Result<Option<SemanticHit>, CacheError>;

    /// Store a response under the partition. `exact_key` is the
    /// request's exact-layer fingerprint: an existing entry with the
    /// same `exact_key` is REPLACED (a `Cache-Control: no-cache`
    /// refresh must update the entry, not stack a duplicate beside
    /// it). `max_entries` caps the policy's entry count where the
    /// backend enforces one (the memory backend evicts oldest-first;
    /// shared backends may ignore it and bound growth by TTL).
    #[allow(clippy::too_many_arguments)]
    async fn store(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        exact_key: &str,
        embedding: Vec<f32>,
        response: ChatResponse,
        ttl: Duration,
        max_entries: u32,
    ) -> Result<(), CacheError>;

    /// Entries held in this process, for an in-process store; `None` for
    /// a shared backend whose contents live elsewhere.
    fn local_entry_count(&self) -> Option<u64> {
        None
    }
}

struct SemanticEntry {
    scope_fp: String,
    exact_key: String,
    embedding: Vec<f32>,
    response: ChatResponse,
    expires_at: Instant,
}

/// One policy's entries. `generation` is the `purge_generation` the
/// entries were stored under; a store or lookup with a different
/// generation treats the whole list as stale (lookups miss, the next
/// store resets it) — that lazy check is what makes purge O(1) without
/// any watch/callback plumbing.
struct PolicyEntries {
    generation: u32,
    entries: VecDeque<SemanticEntry>,
}

/// In-process semantic store for `backend: memory` policies.
#[derive(Default)]
pub struct MemorySemanticCache {
    policies: DashMap<String, PolicyEntries>,
}

impl MemorySemanticCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn entry_count(&self, policy_id: &str) -> usize {
        self.policies
            .get(policy_id)
            .map(|p| p.entries.len())
            .unwrap_or(0)
    }
}

#[async_trait]
impl SemanticCacheStore for MemorySemanticCache {
    /// A walk over the policies, not the entries: bounded by how many
    /// semantic policies are configured.
    fn local_entry_count(&self) -> Option<u64> {
        Some(self.policies.iter().map(|p| p.entries.len() as u64).sum())
    }

    async fn lookup(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        embedding: &[f32],
        threshold: f32,
    ) -> Result<Option<SemanticHit>, CacheError> {
        let Some(policy) = self.policies.get(policy_id) else {
            return Ok(None);
        };
        if policy.generation != generation {
            // Purged since these entries were written; read path stays
            // immutable, the next store resets the list.
            return Ok(None);
        }
        let now = Instant::now();
        let best = best_similarity_by(
            embedding,
            policy
                .entries
                .iter()
                .filter(|entry| entry.scope_fp == scope_fp && entry.expires_at > now)
                .map(|entry| (entry, entry.embedding.as_slice())),
        );
        Ok(best.and_then(|(entry, similarity)| {
            // `> 0.0` (not just `>= threshold`): 0.0 is the degenerate
            // fold — see the trait docs.
            (similarity >= threshold && similarity > 0.0).then(|| SemanticHit {
                response: entry.response.clone(),
                similarity,
                expires_at: entry.expires_at,
            })
        }))
    }

    async fn store(
        &self,
        policy_id: &str,
