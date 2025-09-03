//! Wildcard-aware model resolution (`provider/*` aliases).
//!
//! Client-facing handlers resolve `req.model` through [`resolve_model`] instead
//! of calling `snapshot.models.get_by_name` directly, so a request for
//! `openai/gpt-4o` can be served by an operator-defined `openai/*` wildcard
//! Model. Exact names always win; among wildcards the most specific (longest
//! literal) pattern wins.
//!
//! A wildcard match returns a synthetic clone of the Model with its
//! `model_name` resolved to the concrete upstream id (the captured segment
//! substituted into the template's `*`, or the template kept as-is when it has
//! no `*`). Everything else — id, provider, provider_key_id, rate_limit, cost,
//! guardrail scope — is inherited from the wildcard Model, so downstream
//! dispatch/telemetry treat it like a normal Model and attribution stays on the
//! wildcard Model's id. The client still sees the name it requested, because
//! every handler echoes `req.model` rather than the resolved `display_name`.

use std::sync::Arc;

use aibp_core::wildcard::wildcard_capture;
use aibp_core::{AibpSnapshot, Model, ResourceEntry};

/// Resolve `requested` against the snapshot's Model table, honoring `provider/*`
/// wildcard Models when no exact match exists. Returns `None` if nothing matches.
pub(crate) fn resolve_model(
    snapshot: &AibpSnapshot,
    requested: &str,
) -> Option<Arc<ResourceEntry<Model>>> {
    // Every client-facing handler resolves the caller's `model` here, which
    // makes this the one place that knows what a request ASKED for — the
    // terminal emitters that run after the handler is gone read it back off
    // the request's attribution cell (see `attribution`).
    if let Some(exact) = snapshot.models.get_by_name(requested) {
        crate::attribution::note_requested_model(requested, &exact.id);
        note_dispatchable_entry(&exact);
        return Some(exact);
    }
    let (entry, upstream) = best_wildcard_row(snapshot, requested)?;
    crate::attribution::note_requested_model(requested, &entry.id);
    // A wildcard row is a direct model, and attribution stays on the ROW
    // (see the module docs), so the synthetic clone below inherits its id.
    note_dispatchable_entry(&entry);
    let mut model = entry.value.clone();
    model.model_name = Some(upstream);
    Some(Arc::new(ResourceEntry::new(
        entry.id.clone(),
        model,
        entry.revision,
    )))
}

/// The `model_id` an event that selected no target reports for `entry`:
/// its own id when it dispatches to an upstream itself (a direct or
/// embedding model, or the wildcard row an alias resolved to), empty for a
/// routing group, an ensemble or a semantic router. Those are addressed by
/// the caller and served by something else; their uuid prices nothing, so
/// `model_id` waits for the target an attempt selects.
pub(crate) fn dispatchable_entry_id(entry: &ResourceEntry<Model>) -> &str {
    let model = &entry.value;
    if model.is_routing() || model.is_ensemble() || model.is_semantic() {
        return "";
    }
    &entry.id
}

/// Record [`dispatchable_entry_id`] for the emitters that read the
/// request's attribution cell rather than the entry — the terminal ones
/// that run after the handler is gone (AIBP-Cloud#1571) and
/// [`crate::attribution::unattempted_model_id`].
fn note_dispatchable_entry(entry: &ResourceEntry<Model>) {
    let id = dispatchable_entry_id(entry);
    if !id.is_empty() {
        crate::attribution::note_resolved_entry(id);
    }
}

/// Wildcard fallback: the most specific direct Model whose `*`-glob
/// display name matches the request, plus the substituted upstream model
/// id. Only meaningful when the exact lookup missed.
fn best_wildcard_row(
    snapshot: &AibpSnapshot,
    requested: &str,
) -> Option<(Arc<ResourceEntry<Model>>, String)> {
    let mut best: Option<(usize, Arc<ResourceEntry<Model>>, String)> = None;
    for entry in snapshot.models.entries() {
        let model = &entry.value;
        if !model.display_name.contains('*') {
            continue;
        }
        // Only direct Models can serve a wildcard alias — routers / ensembles /
        // semantic routers have no upstream `model_name` to dispatch.
        if model.is_routing() || model.is_ensemble() || model.is_semantic() {
            continue;
        }
        let Some(capture) = wildcard_capture(&model.display_name, requested) else {
            continue;
        };
        // Specificity = literal (non-`*`) length; longest wins, first on a tie.
        let specificity = model.display_name.len() - 1;
        if best.as_ref().is_none_or(|(s, _, _)| specificity > *s) {
            let upstream = resolve_upstream_model_name(model, &capture);
            best = Some((specificity, entry.clone(), upstream));
        }
    }
    best.map(|(_, entry, upstream)| (entry, upstream))
}

/// Whether `model` is a row that would actually serve the caller-facing
/// name `requested` — an exact `display_name`, or a wildcard glob covering
/// it. Used where a name arrives from somewhere other than a live request
/// body (a client-supplied video id) and must not be echoed back as though
/// the gateway had attested it.
pub(crate) fn row_serves_name(model: &Model, requested: &str) -> bool {
    // The same kind gate `best_wildcard_row` applies: only a direct row can
    // serve a caller-minted alias. Unreachable today on the one surface that
    // calls this — `dispatch::require_provider` rejects those kinds first —
    // but this sits beside the function it mirrors, and it judges an entry
    // the CLIENT named, so the two answer alike rather than by coincidence.
    if model.is_routing() || model.is_ensemble() || model.is_semantic() {
        return false;
    }
