//! The [`GuardrailEmbedder`] the proxy hands to the guardrail chain
//! builders, backing `kind: "semantic"` (AIBP-Cloud#1375).
//!
//! The guardrail crate sits BELOW this one and cannot dispatch an
//! upstream call itself. It could not simply take a `&ProxyState`
//! either: `ProxyState` owns the guardrail index, which owns the chain,
//! which owns the guardrails — a guardrail holding the state back would
//! close an `Arc` cycle and leak the whole graph. So this holds only the
//! two things the dispatch actually needs, the provider hub and a
//! snapshot handle, plus the vector cache.
//!
//! Vector caching is asymmetric on purpose. EXAMPLE prototypes are
//! config: a fixed set per row, worth memoising process-wide so a chain
//! rebuild (any snapshot change, however unrelated) does not re-embed
//! them. SCREENED text is request data: unbounded cardinality, so it is
//! never cached — a cache keyed on user content would grow without
//! limit and would double as a store of exactly the text a content
//! guardrail exists to keep. The prototype half reuses the semantic
//! ROUTER's cache, whose key is already
//! `(embedding_model_id, dimensions, text)`, so the two features share
//! a vector for the same text under the same model instead of each
//! paying for it.

use std::sync::Arc;
use std::time::Duration;

use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AibpSnapshot, Model};
use aibp_gateway::{BridgeError, Hub};
use aibp_guardrails::{EmbedError, EmbedFailure, Embedded, GuardrailEmbedder};
use async_trait::async_trait;

use crate::error::ProxyError;
use crate::semantic::{EmbedTextsError, SemanticVectorCache};

pub struct ProxyGuardrailEmbedder {
    hub: Arc<Hub>,
    snapshot: SnapshotHandle<AibpSnapshot>,
    cache: Arc<SemanticVectorCache>,
}

impl ProxyGuardrailEmbedder {
    pub fn new(
        hub: Arc<Hub>,
        snapshot: SnapshotHandle<AibpSnapshot>,
        cache: Arc<SemanticVectorCache>,
    ) -> Self {
        Self {
            hub,
            snapshot,
            cache,
        }
    }
}

impl std::fmt::Debug for ProxyGuardrailEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProxyGuardrailEmbedder").finish()
    }
}

#[async_trait]
impl GuardrailEmbedder for ProxyGuardrailEmbedder {
    async fn embed(
        &self,
        model_alias: &str,
        model_id: Option<&str>,
        texts: &[String],
        cacheable: bool,
        timeout: Duration,
    ) -> Result<Embedded, EmbedError> {
        if texts.is_empty() {
            // No call, so nothing resolved and nothing to name. Safe
            // because a caller with no texts also produces no score: the
