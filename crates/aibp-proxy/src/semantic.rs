//! Semantic-routing runtime: embed the request, score it against each
//! route's cached example embeddings, and resolve a single direct-model
//! target (or the router's `default`).
//!
//! [`resolve`] produces a one-element `attempt_models` list that the
//! existing chat dispatch loop then drives exactly like a routing target —
//! so semantic routing reuses all of the streaming / failover / telemetry
//! machinery and only adds the "which target" decision on top.
//!
//! A router with a `classifier` block makes the same decision a different
//! way: one call to a hosted decision model ([`classify`]) picks a route by
//! its description. Everything after the pick — the member gates, the
//! failure policy, the served-route attribution — is shared.
//!
//! The scoring core ([`decide`], [`failure_target`]) and the
//! example-vector cache ([`SemanticVectorCache`]) are pure and unit-tested
//! in isolation; the async embedding call lives in [`resolve`].

use std::borrow::Cow;
use std::sync::Arc;

use dashmap::DashMap;

use aibp_core::models::{
    resolve_model_ref, EmbeddingFailureMode, OnEmbeddingFailure, Semantic, SemanticClassifier,
    SemanticRoute, TYPESAFE_PROVIDER,
};
use aibp_core::resource::ResourceEntry;
use aibp_core::{AibpSnapshot, Model};
use aibp_gateway::{EmbeddingRequest, EmbeddingUsageSource, EmbeddingVector};
use aibp_obs::{
    GatewayEmbeddingCall, GatewayEmbeddingOutcome, GatewayEmbeddingPurpose,
    GatewayEmbeddingUsageSource, SemanticAccessLog, SemanticFallback,
};

use crate::error::ProxyError;
use crate::routing::AttemptModel;
use crate::state::ProxyState;

// Scoring primitives are shared with the `kind: "semantic"` guardrail,
// which scores the same way against its example prototypes — one
// implementation in `aibp-core` so the two cannot drift on the
// degenerate cases (length mismatch, zero magnitude, empty prototype
// set).
pub(crate) use aibp_core::best_similarity;

/// Outcome of scoring a request against a semantic router.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RouteDecision {
    /// Index into `Semantic::routes` of the winning route, or `None` when
    /// no route cleared its threshold (the caller falls back to `default`).
    pub winner: Option<usize>,
    /// Per-route aggregated score, aligned with `Semantic::routes`.
    pub scores: Vec<f32>,
}

/// Score `request_vec` against each route's example vectors and pick the
/// highest-scoring route that clears its (per-route or router-level)
/// threshold. `max` aggregation: a route's score is its single
/// best-matching example. `route_example_vecs[i]` are the cached vectors
/// for `semantic.routes[i]`.
pub(crate) fn decide(
    semantic: &Semantic,
    request_vec: &[f32],
    route_example_vecs: &[Vec<Arc<Vec<f32>>>],
) -> RouteDecision {
    let mut scores = Vec::with_capacity(semantic.routes.len());
    for ex_vecs in route_example_vecs {
        // A route with no cached example vectors scores 0.0, not
        // `-inf`: it must lose to every real route without poisoning the
        // comparison.
        scores.push(
            best_similarity(request_vec, ex_vecs.iter().map(|v| v.as_slice())).unwrap_or(0.0),
        );
    }
    let mut winner: Option<usize> = None;
    let mut best = f32::NEG_INFINITY;
    for (i, route) in semantic.routes.iter().enumerate() {
        if scores[i] >= semantic.route_threshold(route) && scores[i] > best {
            best = scores[i];
            winner = Some(i);
        }
    }
    RouteDecision { winner, scores }
}

/// Why a semantic router could not make its decision: the closed vocabulary
/// [`ProxyError::SemanticDecisionFailed`] carries to the caller and the
/// access log. Free text about the failure goes only to the warn line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionFailure {
    ClassifierTimeout,
    /// The classifier answered a non-2xx status, or the call failed in
    /// transport.
    ClassifierUpstream,
    /// The classifier answered 2xx with no usable choice.
    ClassifierInvalidResponse,
    /// The classifier's provider key is missing or not a `typesafe` one.
    ClassifierUnavailable,
    EmbeddingTimeout,
    /// The embedding upstream answered an error, or the call failed in
    /// transport or decoding.
    EmbeddingUpstream,
    /// The embedding model is missing, misconfigured, or returned vectors
    /// that do not fit it.
    EmbeddingUnavailable,
}

impl DecisionFailure {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::ClassifierTimeout => "classifier_timeout",
            Self::ClassifierUpstream => "classifier_upstream",
            Self::ClassifierInvalidResponse => "classifier_invalid_response",
            Self::ClassifierUnavailable => "classifier_unavailable",
            Self::EmbeddingTimeout => "embedding_timeout",
            Self::EmbeddingUpstream => "embedding_upstream",
            Self::EmbeddingUnavailable => "embedding_unavailable",
        }
    }

    fn of_classifier_transport(err: &reqwest::Error) -> (Self, String) {
        let failure = if err.is_timeout() {
            Self::ClassifierTimeout
        } else {
            Self::ClassifierUpstream
        };
        (failure, aibp_gateway::transport_error_message(err))
    }

    fn of_embedding_error(err: &EmbedTextsError) -> Self {
        use aibp_gateway::BridgeError;
        match err {
            EmbedTextsError::Dispatch(ProxyError::Bridge(BridgeError::Timeout { .. })) => {
                Self::EmbeddingTimeout
            }
            EmbedTextsError::Dispatch(ProxyError::Bridge(
                BridgeError::UpstreamStatus { .. }
                | BridgeError::UpstreamInBand { .. }
                | BridgeError::UpstreamDecode(_)
                | BridgeError::TokenExchangeDecode(_)
                | BridgeError::Transport(_)
                | BridgeError::StreamAborted,
            )) => Self::EmbeddingUpstream,
            EmbedTextsError::Dispatch(_) | EmbedTextsError::UnusableResponse(_) => {
                Self::EmbeddingUnavailable
            }
        }
    }
}

impl std::fmt::Display for DecisionFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Direct-model alias to dispatch to when the router cannot decide — the
/// embedding call failed (`on_embedding_failure`), or the classifier call
/// did (`classifier.on_failure`). `None` means the policy is `fail` — the
/// caller returns `503`.
///
/// Each of the two aliases it can return is a model reference in its own
/// right, so both are resolved against the snapshot: an id spelling follows
/// a rename, and an id that resolves to nothing comes back as itself and
/// dispatches nowhere, exactly as a dangling alias does.
pub(crate) fn failure_target<'a>(
    snapshot: &AibpSnapshot,
    semantic: &'a Semantic,
) -> Option<Cow<'a, str>> {
    let policy = match &semantic.classifier {
        Some(classifier) => &classifier.on_failure,
        None => &semantic.on_embedding_failure,
    };
    match policy {
        OnEmbeddingFailure::Mode(EmbeddingFailureMode::Default) => {
            Some(semantic.default_ref(snapshot))
        }
        OnEmbeddingFailure::Mode(EmbeddingFailureMode::Fail) => None,
        OnEmbeddingFailure::Target { target, target_id } => {
            Some(resolve_model_ref(snapshot, target, target_id.as_deref()))
        }
    }
}

/// Per-instance cache of route example-utterance embeddings, populated
/// lazily on the first request that needs them and reused across requests
/// so a steady-state request's logical embedding batch contains only the
/// prompt. Keyed by `(embedding_model_id, dimensions, example_text)` —
/// changing the embedding model or its dimensions auto-invalidates, since
/// a stale vector of the wrong dimension must never be served.
#[derive(Debug, Default)]
pub struct SemanticVectorCache {
    vectors: DashMap<(String, u32, String), Arc<Vec<f32>>>,
}

impl SemanticVectorCache {
    /// Embeddings cached; nothing is ever evicted.
    pub fn entry_count(&self) -> u64 {
        self.vectors.len() as u64
    }

    pub(crate) fn get(
        &self,
        embedding_model_id: &str,
        dimensions: u32,
        text: &str,
    ) -> Option<Arc<Vec<f32>>> {
        self.vectors
            .get(&(embedding_model_id.to_string(), dimensions, text.to_string()))
            .map(|e| e.clone())
    }

    pub(crate) fn insert(
        &self,
        embedding_model_id: &str,
        dimensions: u32,
        text: &str,
        vec: Arc<Vec<f32>>,
    ) {
        self.vectors.insert(
            (embedding_model_id.to_string(), dimensions, text.to_string()),
            vec,
        );
    }
}

/// What a router's decision step produced, before the member gates run.
struct Pick {
    /// Index into `Semantic::routes` of the chosen route; `None` sends the
    /// request to `default`.
    winner: Option<usize>,
    /// The deciding score: the winning (or, with no winner, the best)
    /// route's cosine similarity, or the classifier's confidence.
    score: Option<f64>,
    /// Why there is no winner.
    miss: Option<SemanticFallback>,
}

/// Resolve a semantic router to a single direct-model attempt + the name
/// of the route that matched (`None` when the request fell through to
/// `default`). The returned `Vec<AttemptModel>` always has exactly one
/// element; the chat dispatch loop drives it like any routing target.
///
/// How it decided is published for the request's access-log line
/// ([`crate::attribution::note_semantic_decision`]).
pub(crate) async fn resolve(
    state: &ProxyState,
    snapshot: &AibpSnapshot,
    router_entry: &ResourceEntry<Model>,
    prompt: &str,
    source_ip: &str,
    request_id: &str,
) -> Result<(Vec<AttemptModel>, Option<String>), ProxyError> {
    let semantic = router_entry
        .value
        .semantic
        .as_ref()
        .expect("resolve called on a non-semantic model");
    let router = &router_entry.value;

    // Every alias this function dispatches to is read through the model
    // reference helpers: a router that names its targets by id keeps
    // working across a rename of any of them, and an id that resolves to
    // nothing behaves as the dangling alias it stands in for.
    let default_target = semantic.default_ref(snapshot);

    // No user text to classify (e.g. a system-only or tool-only request):
    // route to `default` without a decision call rather than deciding on
    // an empty string, which could spuriously match a route.
    if prompt.trim().is_empty() {
        note_decision(None, None, Some(SemanticFallback::EmptyPrompt));
        let (attempt, _) =
            select_eligible(state, snapshot, router, source_ip, &default_target, None)?;
        return Ok((vec![attempt], None));
    }

    let pick = match &semantic.classifier {
        Some(classifier) => match classify(snapshot, &semantic.routes, classifier, prompt).await {
            Ok((picked, confidence)) => {
                let confident = confidence >= classifier.min_confidence;
                Ok(Pick {
                    winner: confident.then_some(picked),
                    score: Some(confidence),
                    miss: (!confident).then_some(SemanticFallback::LowConfidence),
                })
            }
            Err((failure, error)) => {
                tracing::warn!(
                    router = %router.display_name,
                    reason = %failure,
                    error = %error,
                    "semantic classifier call failed; applying classifier.on_failure",
                );
                Err(failure)
            }
        },
        None => {
            decide_by_embedding(state, snapshot, router_entry, semantic, prompt, request_id).await
        }
    };
    let pick = match pick {
        Ok(pick) => pick,
        Err(failure) => {
            note_decision(None, None, Some(SemanticFallback::DecisionFailed));
            return fallback(state, snapshot, router, source_ip, semantic, failure);
        }
    };

    let (attempt, route_name): (AttemptModel, Option<String>) = match pick.winner {
        Some(i) => {
            let (attempt, fell_back) = select_eligible(
                state,
                snapshot,
                router,
                source_ip,
                &semantic.routes[i].target_ref(snapshot),
                Some(&default_target),
            )?;
            // `x-aibp-route` reports the route that actually served the
            // request: a winner displaced by its target's gates is a
            // fall-through to `default`, not a served route.
            let name = (!fell_back).then(|| semantic.routes[i].name.clone());
            note_decision(
                name.clone(),
                pick.score,
                fell_back.then_some(SemanticFallback::TargetUnavailable),
