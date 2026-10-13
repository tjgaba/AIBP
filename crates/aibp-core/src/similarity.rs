//! Vector-similarity primitives shared by every embedding-scored
//! feature.
//!
//! Semantic routing (`aibp-proxy`), the semantic cache and the
//! `kind: "semantic"` guardrail (`aibp-guardrails`) all score a request
//! vector against a set of prototype vectors the same way. Keeping ONE
//! implementation here is what stops the three from drifting apart on
//! the degenerate cases below — each of which silently mis-routes,
//! mis-caches or mis-screens rather than failing loudly.

/// Cosine similarity of two equal-length vectors. Returns `0.0` for a
/// length mismatch or a zero-magnitude vector, so a degenerate embedding
/// can never inject `NaN` into a `max` aggregation.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// The best (highest) cosine similarity between `probe` and any
/// prototype, or `None` when there are no prototypes.
///
/// `max` aggregation: a prototype SET scores as its single closest
/// member, so adding an unrelated example widens the set and never
/// dilutes the members already in it. Takes an iterator rather than a
/// slice because callers hold their vectors behind different wrappers
/// (`Vec<f32>` here, `Arc<Vec<f32>>` in the routing cache) and neither
/// should have to allocate a temporary to be scored.
///
/// A non-finite score is SKIPPED, not folded in. [`cosine_similarity`]
/// returns `NaN` when a component overflows f32 to infinity (`inf / inf`),
/// and every comparison against `NaN` is false — so a naive `current >=
/// score` fold lets one poisoned prototype evict a perfectly good score
/// that came before it. Skipping keeps the surviving prototypes'
/// verdict. `None` still means "no prototype scored", which now also
/// covers "every prototype scored non-finite".
pub fn best_similarity<'a>(
    probe: &[f32],
    prototypes: impl IntoIterator<Item = &'a [f32]>,
) -> Option<f32> {
    best_similarity_by(probe, prototypes.into_iter().map(|p| ((), p))).map(|(_, score)| score)
}

/// The item whose vector has the highest cosine similarity to `probe`.
///
/// This is the keyed form of [`best_similarity`]: callers that need the
/// winning prototype's identity (rather than only its score) carry any key
/// alongside each vector. The key can be an index, a cache-entry reference,
/// or another cheap handle; no temporary vector is required.
pub fn best_similarity_by<'a, K>(
    probe: &[f32],
    prototypes: impl IntoIterator<Item = (K, &'a [f32])>,
) -> Option<(K, f32)> {
    let mut best: Option<(K, f32)> = None;
    for (key, p) in prototypes {
        let score = cosine_similarity(probe, p);
        if !score.is_finite() {
            continue;
