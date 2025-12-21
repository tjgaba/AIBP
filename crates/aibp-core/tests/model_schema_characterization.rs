//! Characterization (golden-corpus) test for the `model` resource validator.
//!
//! This pins the EXACT accept/reject behavior of `validate_model`. It was
//! written against the old hand-written `model_schema()` to lock its behavior,
//! then kept green through the single-source-of-truth refactor (the runtime
//! validator is now derived from the `Model` struct + schemars), proving the
//! refactor did not silently widen or narrow the config contract.
//!
//! The only intended behavior change is the `rate_limit.rps` / `rate_limit.rph`
//! pair (see the "FLIPPED by the single-source refactor" section): the old
//! validator wrongly rejected them even though the `RateLimit` struct and the
//! rate limiter support them, so they now ACCEPT — the deliberate bug fix.

use aibp_core::models::schema::{unknown_field_paths, validate_model};
use serde_json::{json, Value};

/// Assert that the current `validate_model` ACCEPTS `value`.
///
/// An accepted document is one this build fully understands, so it must also
/// report no unknown fields — the loader derives that report from the strict
/// schema and runs it on every model row, where a false positive would be a
/// permanent partial-compat warning on a healthy fleet.
#[track_caller]
fn accept(label: &str, value: Value) {
    if let Err(e) = validate_model(&value) {
        panic!("expected ACCEPT for `{label}`, got reject: {e}");
    }
    let unknown = unknown_field_paths("model", &value);
    assert!(
        unknown.is_empty(),
        "`{label}` is fully valid but reports unknown fields: {unknown:?}"
    );
}

/// Assert that the current `validate_model` REJECTS `value`.
#[track_caller]
fn reject(label: &str, value: Value) {
    if validate_model(&value).is_ok() {
        panic!("expected REJECT for `{label}`, but it was accepted");
    }
}

// ---------------------------------------------------------------------------
// ACCEPT — the three valid model shapes and their optional fields.
// ---------------------------------------------------------------------------

#[test]
fn accept_direct_minimal() {
    accept(
        "direct minimal",
        json!({
            "display_name": "m",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-1"
        }),
    );
}

#[test]
fn accept_direct_full() {
    accept(
        "direct with every optional field",
        json!({
            "display_name": "m",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-1",
            "timeout": 30000,
            "stream_timeout": 2500,
            "rate_limit": {"tpm": 1, "tpd": 1, "rpm": 1, "rpd": 1, "concurrency": 1},
            "allowed_cidrs": ["10.0.0.0/8"],
            "cost": {"input_per_1k": 0.0, "output_per_1k": 1.5},
            "background_model_check": {
                "enabled": true,
                "interval_seconds": 5,
                "timeout_seconds": 1,
                "prompt": "ok",
                "max_tokens": 1,
                "ignore_statuses": [408, 429],
                "stale_after_seconds": 1
            },
            "cooldown": {
                "enabled": true,
                "default_seconds": 0,
                "max_seconds": 1,
                "honor_retry_after": true,
                "trigger_statuses": [429, 503],
                "trigger_on_timeout": true,
                "trigger_on_transport": true
            }
        }),
    );
}

#[test]
fn accept_provider_with_dot() {
    // #417 regression guard: real models.dev ids like `wafer.ai` contain a dot.
    accept(
        "provider wafer.ai",
        json!({
            "display_name": "m",
            "provider": "wafer.ai",
            "model_name": "x",
            "provider_key_id": "pk-1"
        }),
    );
}

#[test]
fn accept_routing_minimal() {
    accept(
        "routing minimal",
        json!({
            "display_name": "r",
            "routing": {"targets": [{"model": "m"}]}
        }),
    );
}

#[test]
fn accept_routing_full() {
    accept(
        "routing with all LIVE knobs + shared optionals",
        json!({
            "display_name": "r",
            "routing": {
                "strategy": "consistent_hash",
                "hash_on": [{"type": "header", "name": "x-session-id"}, {"type": "api_key"}],
                "targets": [
                    {"model": "a", "weight": 3},
                    {"model": "b", "weight": 1, "priority": -1}
                ],
                "retries": 2,
                "max_fallbacks": 1,
                "retry_on_429": true,
                "when_all_unavailable": "try_anyway"
            },
            "timeout": 1000,
            "rate_limit": {"rpm": 10},
            "allowed_cidrs": ["10.0.0.0/8"]
        }),
    );
}

#[test]
fn strict_rejects_dead_knobs_per_kind_but_lenient_loads_them() {
    // Kind policy (model-kind audit): generic call knobs resolve
    // member → group → deployment default wherever a group slot exists;
    // model-specific knobs are direct-only. A knob the shape never
    // resolves is REJECTED at write time — accepted-but-unread config is
    // the #962 class — while the lenient read path keeps loading stored
    // rows (the loader strips the field and reports partial compat).
    let cases = [
        (
            "routing + top-level retries",
            json!({
                "display_name": "r",
                "routing": {"targets": [{"model": "m"}]},
                "retries": 2
            }),
        ),
