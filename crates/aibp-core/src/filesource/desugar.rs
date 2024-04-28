//! File-only sugar → canonical resource documents.
//!
//! The resources file accepts a small amount of sugar on top of the
//! canonical resource shapes (`schemas/resources/*.schema.json`):
//!
//! - `models[].provider_key` — a provider-key *name*, resolved to the
//!   derived `provider_key_id`. Mutually exclusive with an explicit
//!   `provider_key_id`.
//! - `api_keys[].display_name` — required file-side identity, stripped
//!   before validation (the canonical `api_key` document has no name
//!   field).
//! - `api_keys[].key_env` — the NAME of an environment variable whose
//!   value is the plaintext caller key; hashed to `key_hash` (SHA-256,
//!   lowercase hex — [`crate::models::ApiKey::hash_bearer`]) and then
//!   dropped. Exactly one of `key_env` / `key_hash` must be present.
//! - `rate_limit_policies[].scope_ref` — for `scope: api_key` /
//!   `scope: model`, a *name* resolved to the referenced entry's derived
//!   id; other scopes pass through verbatim.
//! - `rate_limit_policies[].conditions[]` — leaves on the `api_key` /
//!   `model` dimensions resolve their value name(s) the same way,
//!   recursively through group nodes; other dimensions pass through.
//!
//! Everything this module emits must be exactly a canonical resource
//! document: the caller then runs the same JSON-Schema validators and
//! typed serde models the etcd path uses. Canonical schemas are not
//! relaxed for the file source.

use serde_json::Value;
use std::collections::BTreeMap;
use uuid::Uuid;

use super::yaml::EnvLookup;

/// Fixed UUIDv5 namespace for deterministic file-resource ids.
///
/// Derived once as `uuid5(NAMESPACE_URL,
/// "https://github.com/api7/aibp#resources-file")` and pinned here so
/// the value can never drift; a unit test re-derives it. Every resource
/// loaded from the file gets `uuid5(FILE_RESOURCE_NAMESPACE,
/// "<kind>/<identity>")` — stable across reloads and across processes,
/// so references and rate-limit counters keyed by id survive a SIGHUP.
pub const FILE_RESOURCE_NAMESPACE: Uuid = Uuid::from_bytes([
    0x63, 0xe5, 0x0a, 0xb2, 0x67, 0x7a, 0x54, 0xd3, 0x8d, 0x1e, 0xc0, 0xcb, 0x29, 0xce, 0xae, 0x94,
]);

/// Deterministic id for a file-defined resource: UUIDv5 over
/// `"<kind>/<identity>"` in [`FILE_RESOURCE_NAMESPACE`].
pub fn derive_id(kind: &str, identity: &str) -> String {
    Uuid::new_v5(
        &FILE_RESOURCE_NAMESPACE,
        format!("{kind}/{identity}").as_bytes(),
    )
    .to_string()
}

/// How a kind names its entries in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdentityField {
    /// `display_name` (provider_keys, models, api_keys).
    DisplayName,
    /// `name` (guardrails, cache_policies, observability_exporters,
    /// rate_limit_policies).
    Name,
    /// `name`, with `display_name` accepted as the alternative spelling
    /// (mcp_servers, a2a_agents — mirroring their schemas).
    NameOrDisplayName,
    /// A fixed constant — the kind is a per-file singleton
    /// (mcp_auth_settings) whose entries carry no identity field of
    /// their own. Every entry shares the constant, so a second entry
    /// trips the pass-1 duplicate check.
    Fixed(&'static str),
    /// The `(guardrail_id, scope_type, scope_id)` triple
    /// (guardrail_attachments). An attachment has no name of its own,
    /// and that triple is exactly what the control plane makes unique,
    /// so it is the file's identity too — attaching the same guardrail
    /// to the same target twice is a pass-1 duplicate.
    AttachmentTriple,
}

impl IdentityField {
    /// Human description for "missing identity" errors.
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::DisplayName => "display_name",
            Self::Name => "name",
            Self::NameOrDisplayName => "name (or display_name)",
            Self::Fixed(_) => "the singleton identity",
            Self::AttachmentTriple => "guardrail_id + scope_type (+ scope_id)",
        }
    }

    /// Extract the identity string from a JSON entry, if present and a
    /// non-empty string.
    pub(crate) fn extract(self, doc: &Value) -> Option<String> {
        let field = |key: &str| {
            doc.get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        match self {
            Self::DisplayName => field("display_name"),
            Self::Name => field("name"),
            Self::NameOrDisplayName => field("name").or_else(|| field("display_name")),
            Self::Fixed(v) => Some(v.to_string()),
            // Composed from the file-level names, before desugaring
            // rewrites them to derived ids, so the identity a duplicate
            // is reported against is what the operator actually wrote.
            // `-` stands in for an absent scope_id (scope_type: env),
            // which cannot collide with a resolved name because the
            // triple always carries the scope_type as well.
            Self::AttachmentTriple => {
                let guardrail = field("guardrail_id")?;
                let scope_type = field("scope_type")?;
                let scope = field("scope_id").unwrap_or_else(|| "-".to_string());
                Some(format!("{guardrail}/{scope_type}/{scope}"))
            }
        }
    }
}

/// Per-kind identity → derived-id map, built in the first pass so later
/// sugar (name references) can resolve against every defined entry.
pub(crate) type IdentityMaps = BTreeMap<&'static str, BTreeMap<String, String>>;

fn known_names(maps: &IdentityMaps, kind: &str) -> String {
    let names: Vec<&str> = maps
        .get(kind)
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();
    if names.is_empty() {
        format!("no {kind} are defined in this file")
    } else {
        format!("defined {kind}: {}", names.join(", "))
    }
}

/// `models[].provider_key` (name) → `provider_key_id` (derived id), and
/// the same sugar on a semantic router's `classifier`, which references its
/// Provider Key exactly the way a model does.
pub(crate) fn desugar_model(doc: &mut Value, maps: &IdentityMaps) -> Result<(), String> {
    let Some(obj) = doc.as_object_mut() else {
        return Ok(()); // non-object entries error upstream
    };
    desugar_provider_key_ref(obj, maps, "")?;
    if let Some(Value::Object(classifier)) = obj
        .get_mut("semantic")
        .and_then(|s| s.get_mut("classifier"))
    {
        desugar_provider_key_ref(classifier, maps, "semantic.classifier.")?;
    }
    Ok(())
}

fn desugar_provider_key_ref(
    obj: &mut serde_json::Map<String, Value>,
    maps: &IdentityMaps,
    at: &str,
) -> Result<(), String> {
    let Some(name_value) = obj.get("provider_key") else {
        return Ok(());
    };
    let Some(name) = name_value.as_str() else {
        return Err(format!(
            "`{at}provider_key` must be a string (a provider key display_name)"
        ));
    };
    if obj.contains_key("provider_key_id") {
        return Err(format!(
            "`{at}provider_key` (a name reference) and `{at}provider_key_id` are mutually \
             exclusive — set exactly one"
        ));
    }
    let resolved = maps
        .get("provider_keys")
        .and_then(|m| m.get(name))
        .cloned()
        .ok_or_else(|| {
            format!(
                "`{at}provider_key` references unknown provider key {name:?} ({})",
                known_names(maps, "provider_keys")
            )
        })?;
    obj.remove("provider_key");
    obj.insert("provider_key_id".into(), Value::String(resolved));
    Ok(())
}

/// `passthrough_routes[].provider_key` (name) → `provider_key_id` and
/// `passthrough_routes[].anonymous_key` (name) → `anonymous_key_id`
/// (derived ids). Name references are the file-mode ergonomic form; an
/// unknown name is a load error listing the candidates, so a typo can
/// never become a route that 400s on every request at runtime.
pub(crate) fn desugar_passthrough_route(
