//! JSON Schema Draft 2020-12 validators for every entity written via the
//! Admin API (spec §2, §3).
//!
//! The flow on write is:
//! ```text
//! 1. parse bytes as serde_json::Value
//! 2. validator.validate(&value)       → emits detailed field path on failure
//! 3. serde deserialise into the typed struct (cheap after schema passes)
//! 4. duplicate-name check vs snapshot
//! 5. etcd txn commit
//! ```
//!
//! Two validator sets exist since issue #871 (strict write / lenient read):
//!
//! - **Strict** ([`SCHEMAS`], the plain `validate_*` functions): unknown
//!   fields are rejected (where a resource closes them). Used by the
//!   in-repo declarative writers — `aibp validate` and the file
//!   source — so typos keep failing loud, and published as the
//!   resource schema files in `schemas/resources/` — the write
//!   contract. (The control plane validates against its own API
//!   schema; raw direct etcd puts are only checked on read.)
//! - **Lenient** ([`LENIENT_SCHEMAS`], the `validate_*_lenient` functions):
//!   unknown fields pass; every other constraint (types, required, ranges,
//!   closed enums) still applies. Used only by the etcd snapshot loader so a
//!   document written by a newer control plane loads with its extra fields
//!   ignored — and reported — instead of whole-row rejected.
//!
//! Both sets build from the same per-resource producers; strictness is a
//! mechanical pair of passes over the produced value — [`close_unknown_fields`]
//! for the write set, [`open_unknown_fields`] for the read set — so the two
//! can never drift field-wise. Every closure, whether the write pass placed it
//! or a producer injected it by hand (the `observability_exporter` and
//! guardrail kind branches, the guardrail tagged sub-enums, the untagged
//! `ConditionNode`/`OnEmbeddingFailure` variants), belongs to the write set
//! alone: the read pass strips `additionalProperties: false` at EVERY depth,
//! so an optional field a newer control plane added inside a nested config
//! object is ignored instead of taking the whole row down with it.
//!
//! Tolerated is not the same as silent. Unknown fields inside serde-buffered
//! content — everything under the guardrail/exporter `#[serde(flatten)]`ed
//! tagged config, or inside an untagged variant — never reach
//! `serde_ignored`, so the loader takes their paths from
//! [`unknown_field_paths`], which reads them off the strict schema.
//!
//! The watch path reuses step 2 on incoming events — malformed payloads are
//! skipped with a warning and do not take down the gateway.

use crate::models::model::Model;
use jsonschema::Validator;
use once_cell::sync::Lazy;
use serde_json::{json, Value};
use std::sync::Arc;
use thiserror::Error;

/// Cached compiled schemas. Compiling on every write would be wasteful; the
/// schemas are static, so we build them once. This is the **strict** set:
/// unknown fields fail validation wherever the resource model closes them.
pub struct Schemas {
    pub model: Validator,
    pub apikey: Validator,
    pub provider_key: Validator,
    pub guardrail: Validator,
    pub guardrail_attachment: Validator,
    pub cache_policy: Validator,
    pub observability_exporter: Validator,
    pub rate_limit_policy: Validator,
    pub mcp_server: Validator,
    pub mcp_policy: Validator,
    pub a2a_agent: Validator,
    pub oidc_provider: Validator,
    pub claim_mapping: Validator,
    pub passthrough_route: Validator,
    pub mcp_auth_settings: Validator,
    pub pricing: Validator,
    pub team: Validator,
    pub user: Validator,
    pub budget: Validator,
    pub budget_policy: Validator,
}

pub static SCHEMAS: Lazy<Arc<Schemas>> = Lazy::new(|| Arc::new(Schemas::compile(true)));

/// The **lenient** twin of [`SCHEMAS`]: same producers, without the
/// [`close_unknown_fields`] pass. Only the etcd snapshot loader validates
/// against this set (issue #871); every write path stays on [`SCHEMAS`].
pub static LENIENT_SCHEMAS: Lazy<Arc<Schemas>> = Lazy::new(|| Arc::new(Schemas::compile(false)));

/// Every resource with a runtime validator, by the name
/// [`resource_root_schema`] takes. The published schema files and the
/// validator sets are built from this list, so a new resource cannot reach
/// one without reaching the other.
pub const RESOURCES: [&str; 20] = [
    "model",
    "api_key",
    "provider_key",
    "guardrail",
    "guardrail_attachment",
    "cache_policy",
    "observability_exporter",
    "rate_limit_policy",
    "mcp_server",
    "mcp_policy",
    "a2a_agent",
    "oidc_provider",
    "claim_mapping",
    "passthrough_route",
    "mcp_auth_settings",
    "pricing",
    "team",
    "user",
    "budget",
    "budget_policy",
];

/// Whether a resource's write contract closes unknown top-level fields.
/// `cache_policy`, `guardrail`, `guardrail_attachment` and
/// `observability_exporter` historically ship open root schemas (documented
/// on their producers), so the strict closing pass skips them. Shared by
/// [`Schemas::compile`] and the resource schema published by `dump-schema`,
/// so the enforced write contract and the published one cannot drift.
fn closes_on_write(resource: &str) -> bool {
    !matches!(
        resource,
        "cache_policy" | "guardrail" | "guardrail_attachment" | "observability_exporter"
    )
}

/// The canonical schema of one resource, as enforced on the given path.
/// `strict` selects the write contract (unknown fields rejected wherever the
/// resource closes them); `!strict` the etcd read contract (unknown fields
/// tolerated). This is the single producer both validator sets and the
/// `dump-schema` binary build from.
pub fn resource_root_schema(resource: &str, strict: bool) -> Value {
    let mut schema = match resource {
        "model" => model_root_schema(strict),
        "api_key" => apikey_root_schema(strict),
        "provider_key" => provider_key_root_schema(),
        "guardrail" => guardrail_root_schema(strict),
        "guardrail_attachment" => guardrail_attachment_root_schema(),
        "cache_policy" => cache_policy_root_schema(),
        "observability_exporter" => observability_exporter_root_schema(strict),
        "rate_limit_policy" => rate_limit_policy_root_schema(),
        "mcp_server" => mcp_server_root_schema(strict),
        "mcp_policy" => mcp_policy_root_schema(strict),
        "a2a_agent" => a2a_agent_root_schema(),
        "oidc_provider" => oidc_provider_root_schema(),
        "claim_mapping" => claim_mapping_root_schema(),
        "passthrough_route" => passthrough_route_root_schema(),
        "mcp_auth_settings" => mcp_auth_settings_root_schema(),
        "pricing" => pricing_root_schema(),
        "team" => team_root_schema(strict),
        "user" => user_root_schema(strict),
        "budget" => budget_root_schema(strict),
        "budget_policy" => budget_policy_root_schema(),
        other => panic!("unknown resource {other:?}"),
    };
    if strict {
        if closes_on_write(resource) {
            close_unknown_fields(&mut schema);
        }
    } else {
        open_unknown_fields(&mut schema);
    }
    schema
}

impl Schemas {
    fn compile(strict: bool) -> Self {
        let build = |resource: &str| {
            jsonschema::options()
                .build(&resource_root_schema(resource, strict))
                .unwrap_or_else(|e| panic!("{resource} schema is well-formed: {e}"))
        };
        Self {
            model: build("model"),
            apikey: build("api_key"),
            provider_key: build("provider_key"),
            guardrail: build("guardrail"),
            guardrail_attachment: build("guardrail_attachment"),
            cache_policy: build("cache_policy"),
            observability_exporter: build("observability_exporter"),
            rate_limit_policy: build("rate_limit_policy"),
            mcp_server: build("mcp_server"),
            mcp_policy: build("mcp_policy"),
            a2a_agent: build("a2a_agent"),
            oidc_provider: build("oidc_provider"),
            claim_mapping: build("claim_mapping"),
            passthrough_route: build("passthrough_route"),
            mcp_auth_settings: build("mcp_auth_settings"),
            pricing: build("pricing"),
            team: build("team"),
            user: build("user"),
            budget: build("budget"),
            budget_policy: build("budget_policy"),
        }
    }
}

/// Close a produced resource schema against unknown fields: insert
/// `additionalProperties: false` on the root object and on every
/// `definitions` entry that is a plain object schema (has `properties`).
///
/// This reproduces exactly what `#[serde(deny_unknown_fields)]` made
/// `schemars` emit before issue #871 moved strictness out of the structs:
///
/// - conditional/overlay subschemas (`oneOf`/`anyOf`/`allOf`/`if` branches)
///   are never touched — closing an `if`/`then` overlay would reject every
///   field the overlay does not list;
/// - an existing `additionalProperties` value is preserved, whether the
///   deliberate `false` on hand-closed branches or the value schema of a
///   map-typed field;
/// - enum-shaped definitions (no `properties`) are skipped.
pub fn close_unknown_fields(schema: &mut Value) {
    close_object(schema);
    close_definitions(schema);
}

/// Insert `additionalProperties: false` on one schema node, if it is a plain
/// object schema that has not already stated its own answer.
fn close_object(node: &mut Value) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    if obj.contains_key("properties") && !obj.contains_key("additionalProperties") {
        obj.insert("additionalProperties".to_string(), json!(false));
    }
}

/// Close every struct-shaped `definitions` entry, leaving the root alone.
/// Used on its own by the producers of resources whose ROOT stays open on the
/// write path but whose nested structs do not (`guardrail`).
fn close_definitions(schema: &mut Value) {
    if let Some(Value::Object(defs)) = schema.get_mut("definitions") {
        for def in defs.values_mut() {
            close_object(def);
        }
    }
}

/// Open a produced resource schema against unknown fields at EVERY depth:
/// drop `additionalProperties: false` wherever it sits — the root, a
/// `definitions` entry, a `oneOf`/`anyOf` branch, a nested property.
///
/// Not a mirror of [`close_unknown_fields`], deliberately. Closing is a
/// shallow, hand-placed decision (closing an `if`/`then` overlay would reject
/// every field the overlay does not list), so it touches only the root and
/// the definitions. Opening has to reach everywhere a closure can be written
/// — including the ones `schemars` renders from a nested
/// `#[serde(deny_unknown_fields)]` struct and the ones a producer injects by
/// hand — because a closure the read path leaves standing is a whole stored
/// row lost the first time a newer control plane adds a field under it.
///
/// The read set is therefore free of `additionalProperties: false` by
/// construction, which is what makes "an additive optional field is ignored
/// by older data planes" true at every nesting depth instead of only at the
/// document root.
pub fn open_unknown_fields(schema: &mut Value) {
    match schema {
        Value::Object(obj) => {
            if obj.get("additionalProperties") == Some(&Value::Bool(false)) {
                obj.remove("additionalProperties");
            }
            for child in obj.values_mut() {
                open_unknown_fields(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                open_unknown_fields(item);
            }
        }
        _ => {}
    }
}

/// The resources whose unknown-field report cannot come from
/// `serde_ignored`, mapped to their strict schema.
///
/// `serde_ignored` reports a field only when the ignored-field callback
/// fires, and it never fires inside serde-buffered content: a
/// `#[serde(flatten)]`ed internally-tagged enum (the entire `guardrail` and
/// `observability_exporter` config subtree) and untagged variants
/// (`ConditionNode`, `OnEmbeddingFailure`) are deserialised from a buffered
/// `Content`, out of the wrapper's sight. Those are exactly the places the
/// read schema now leaves open, so without a second source the tolerance
/// would be silent.
///
/// A resource listed here must not carry a schema-hidden but
/// serde-consumed field — a `#[schemars(skip)]` tombstone. This walk reads
/// known field names off the schema, so a field the schema does not mention
/// would be reported as unknown on every row that carries it.
static REPORT_SCHEMAS: Lazy<Vec<(&'static str, Value)>> = Lazy::new(|| {
    [
        "guardrail",
        "observability_exporter",
        "model",
        "rate_limit_policy",
    ]
    .into_iter()
    .map(|resource| (resource, resource_root_schema(resource, true)))
    .collect()
});

/// Paths of the fields `value` carries that this build's write contract for
/// `resource` does not know, at every depth — the loader's unknown-field
/// report for the resources `serde_ignored` cannot see into
/// ([`REPORT_SCHEMAS`]). Returns an empty vector for every other resource.
///
/// `jsonschema` cannot stand in for this: a `oneOf` failure collapses to one
/// root-level "not valid under any of the schemas" error that names no field,
/// and every guardrail and exporter document is a `oneOf`.
///
/// Conservative by construction. A key is reported only when NO branch
/// applicable at that position declares it, so cross-kind leakage (a
/// `datadog` exporter carrying an `otlp_http` field) does not show up here —
/// that is a malformed document, not a field from a newer build, and the
/// write path rejects it. Map-valued fields (`headers`,
/// `severity_threshold_by_category`, `effort_mapping`) declare a value
/// schema every key falls back to, so their keys are never unknown —
/// including the one key `effort_mapping` additionally declares as a
/// property.
pub fn unknown_field_paths(resource: &str, value: &Value) -> Vec<String> {
    let Some((_, schema)) = REPORT_SCHEMAS.iter().find(|(name, _)| *name == resource) else {
        return Vec::new();
    };
    let empty = serde_json::Map::new();
    let definitions = schema
        .get("definitions")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let mut out = Vec::new();
    collect_unknown_fields(&[schema], definitions, value, "", &mut out);
    out
}

/// Flatten the schema nodes that apply to one value position: the node
/// itself, whatever its `$ref` names, and every `allOf`/`oneOf`/`anyOf`
/// member. Branch selection is deliberately skipped — the union of what all
/// branches declare is what keeps [`unknown_field_paths`] conservative.
fn expand_applicable<'a>(
    nodes: &[&'a Value],
    definitions: &'a serde_json::Map<String, Value>,
) -> Vec<&'a Value> {
    let mut pending: Vec<&Value> = nodes.to_vec();
    let mut applicable = Vec::new();
    while let Some(node) = pending.pop() {
        let Some(obj) = node.as_object() else {
            continue;
        };
        if let Some(name) = obj
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|r| r.strip_prefix("#/definitions/"))
        {
            if let Some(target) = definitions.get(name) {
                pending.push(target);
            }
        }
        for combinator in ["allOf", "oneOf", "anyOf"] {
            if let Some(Value::Array(members)) = obj.get(combinator) {
                pending.extend(members.iter());
            }
        }
        if obj.contains_key("properties")
            || obj.contains_key("additionalProperties")
            || obj.contains_key("items")
        {
            applicable.push(node);
        }
    }
    applicable
}

fn collect_unknown_fields(
    nodes: &[&Value],
    definitions: &serde_json::Map<String, Value>,
    value: &Value,
    path: &str,
    out: &mut Vec<String>,
) {
    let applicable = expand_applicable(nodes, definitions);
    match value {
        Value::Object(fields) => {
            // Nothing here describes an object shape (a `true` schema, an
            // enum) — no field name can be called unknown against it.
            if !applicable.iter().any(|n| n.get("properties").is_some()) {
                return;
            }
            for (key, child) in fields {
                let mut child_nodes: Vec<&Value> = Vec::new();
                for node in &applicable {
                    if let Some(declared) = node.get("properties").and_then(|p| p.get(key)) {
                        child_nodes.push(declared);
                    } else if let Some(values) = node
                        .get("additionalProperties")
                        .filter(|v| v.is_object() || **v == Value::Bool(true))
                    {
                        child_nodes.push(values);
                    }
                }
                let child_path = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                if child_nodes.is_empty() {
                    out.push(child_path);
                } else {
                    collect_unknown_fields(&child_nodes, definitions, child, &child_path, out);
                }
            }
        }
        Value::Array(items) => {
            let item_nodes: Vec<&Value> = applicable
                .iter()
                .filter_map(|node| node.get("items"))
                .collect();
            if item_nodes.is_empty() {
                return;
            }
            for (index, item) in items.iter().enumerate() {
                collect_unknown_fields(
                    &item_nodes,
                    definitions,
                    item,
                    &format!("{path}.{index}"),
                    out,
                );
            }
        }
        _ => {}
    }
}

#[derive(Debug, Error)]
#[error("schema validation failed at `{path}`: {message}")]
pub struct SchemaError {
    pub path: String,
    pub message: String,
}

/// Run a compiled validator and collapse all errors into a single
/// human-readable message containing the first failing JSON pointer.
pub fn validate(validator: &Validator, value: &Value) -> Result<(), SchemaError> {
    let mut errors = validator.iter_errors(value);
    if let Some(err) = errors.next() {
        return Err(SchemaError {
            path: err.instance_path().to_string(),
            // Mask instance values in the message. Validation errors flow
            // into logs, the rejection buffer surfaced upstream, and admin
            // 400 bodies — and resource documents carry credentials. The
            // renamed-field `anyOf` (see `accept_renamed_field`) sits at
            // the document root, so its unmasked message would echo the
            // whole stored document, credentials included.
            message: err.masked().to_string(),
        });
    }
    Ok(())
}

/// Strict model validation, with the per-kind dead-knob case named.
///
/// The model schema is a five-branch `oneOf` (one per kind), so when a
/// document carries a knob its kind never resolves, EVERY branch fails
/// and the first error `jsonschema` reports is the root-level "not valid
/// under any of the schemas" — true, but it does not say which field is
/// at fault. That is the one failure mode the strict path exists to
/// produce (`model_one_of_strict`), so it is worth naming.
///
/// The field list comes from [`Model::strip_kind_inapplicable`], the same
/// function the lenient loader uses to strip and report these knobs, so
/// the two paths cannot disagree about which knob is dead on which kind.
///
/// Best-effort by construction: a document that fails for any other
/// reason — an unknown field, a wrong type, a missing requirement — may
/// not deserialise at all, and keeps the generic message. Only the field
/// NAMES are added, never instance values, so this respects the masking
/// contract in [`validate`].
///
/// A dead knob is only reported when it is the WHOLE story: the document
/// is re-validated with exactly those fields removed, and the message is
/// replaced only if it then passes. A document that carries a dead knob
/// AND an independent violation keeps the original error, which points
/// at the other problem and is the more useful of the two — replacing it
/// would leave `path` and `message` describing different fields.
pub fn validate_model(value: &Value) -> Result<(), SchemaError> {
    let err = match validate(&SCHEMAS.model, value) {
        Ok(()) => return Ok(()),
        Err(err) => err,
    };
    let Ok(mut model) = serde_json::from_value::<Model>(value.clone()) else {
        return Err(err);
    };
    let dead = model.strip_kind_inapplicable();
    if dead.is_empty() {
        return Err(err);
    }
    // Probe the ORIGINAL document minus the dead fields rather than
    // re-serialising `model`: a serde round-trip drops unknown fields
    // and materialises defaults, either of which could make the probe
    // pass while the real document still fails. Every dead knob is a
    // top-level field.
    let mut probe = value.clone();
    match probe.as_object_mut() {
        Some(obj) => {
            for field in &dead {
                obj.remove(*field);
            }
        }
        None => return Err(err),
    }
    if validate(&SCHEMAS.model, &probe).is_err() {
        return Err(err);
    }
    // strip_kind_inapplicable reports only on these non-direct shapes.
    let kind = if model.is_routing() {
        "a model group"
    } else if model.is_ensemble() {
        "an ensemble"
    } else if model.is_embedding() {
        "an embedding model"
    } else {
        "a semantic router"
    };
    Err(SchemaError {
        path: err.path,
        message: format!(
            "{} not accepted on {kind}",
            dead.iter()
                .map(|f| format!("`{f}`"))
                .collect::<Vec<_>>()
                .join(", "),
        ),
    })
}

pub fn validate_apikey(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.apikey, value)
}

pub fn validate_provider_key(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.provider_key, value)
}

pub fn validate_guardrail(value: &Value) -> Result<(), SchemaError> {
    match validate(&SCHEMAS.guardrail, value) {
        Ok(()) => Ok(()),
        Err(err) => Err(name_unknown_fields(
            "guardrail",
            &SCHEMAS.guardrail,
            value,
            name_missing_semantic_threshold(value, err),
        )),
    }
}

/// Name the similarity threshold a `kind: semantic` row left out.
///
/// A guardrail document is a `oneOf`, so the conditional requirement in the
/// semantic branch collapses to the same root-level "not valid under any of
/// the schemas" every branch failure does — true, and useless to the
/// operator who simply has not chosen a number yet. This is the most
/// ordinary write-path error for this kind, because there is no default to
/// fall back on.
///
/// Same discipline as [`name_unknown_fields`]: the message is replaced only
/// when the missing threshold is the WHOLE story. The document is
/// re-validated with the absent keys filled in, and one that also violates
/// something else keeps the original error, which points at the other
/// problem.
///
/// It deliberately does not suggest a value. Cosine scales differ enough
/// between embedding models that any number printed here would be wrong for
/// most rows, and a suggested number is one an operator will take.
fn name_missing_semantic_threshold(value: &Value, err: SchemaError) -> SchemaError {
    let Some(fields) = value.as_object() else {
        return err;
    };
    if fields.get("kind").and_then(Value::as_str) != Some("semantic") {
        return err;
    }
    let listed = |examples: &str| {
        fields
            .get(examples)
            .and_then(Value::as_array)
            .is_some_and(|list| !list.is_empty())
    };
    let missing: Vec<&str> = [
        ("deny_examples", "deny_threshold"),
        ("allow_examples", "allow_threshold"),
    ]
    .into_iter()
    .filter(|(examples, threshold)| listed(examples) && !fields.contains_key(*threshold))
    .map(|(_, threshold)| threshold)
    .collect();
    if missing.is_empty() {
        return err;
    }
    let mut probe = value.clone();
    if let Some(fields) = probe.as_object_mut() {
        for threshold in &missing {
            fields.insert((*threshold).to_string(), json!(0.5));
        }
    }
    if validate(&SCHEMAS.guardrail, &probe).is_err() {
        return err;
    }
    SchemaError {
        path: err.path,
        message: format!(
            "{} required: a similarity threshold has no portable default, \
             because cosine scores are not comparable across embedding \
             models. Measure one against `embedding_model` on your own \
             traffic and set it explicitly.",
            missing
                .iter()
                .map(|threshold| format!("`{threshold}`"))
                .collect::<Vec<_>>()
                .join(" and "),
        ),
    }
}

pub fn validate_cache_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.cache_policy, value)
}

pub fn validate_pricing(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.pricing, value)
}

pub fn validate_observability_exporter(value: &Value) -> Result<(), SchemaError> {
    match validate(&SCHEMAS.observability_exporter, value) {
        Ok(()) => Ok(()),
        Err(err) => Err(name_unknown_fields(
            "observability_exporter",
            &SCHEMAS.observability_exporter,
            value,
            err,
        )),
    }
}

/// Replace a `oneOf` rejection with the unknown field names behind it.
///
/// `jsonschema` collapses every branch failure of a `oneOf` into one
/// root-level "not valid under any of the schemas" — true, but naming no
/// field, and a guardrail or exporter document IS a `oneOf`, so its most
/// ordinary write-path error (a typo) arrives unreadable. The strict schema
/// knows every field name, which is what [`unknown_field_paths`] reads.
///
/// Same discipline as [`validate_model`]: the names replace the message only
/// when they are the WHOLE story. The document is re-validated with exactly
/// those fields removed, and one that also violates something else keeps the
/// original error, which points at the other problem. Only field NAMES are
/// added, never instance values, so the masking contract in [`validate`]
/// holds.
fn name_unknown_fields(
    resource: &str,
    validator: &Validator,
    value: &Value,
    err: SchemaError,
) -> SchemaError {
    let unknown = unknown_field_paths(resource, value);
    if unknown.is_empty() {
        return err;
    }
    let mut probe = value.clone();
    for path in &unknown {
        remove_path(&mut probe, path);
    }
    if validate(validator, &probe).is_err() {
        return err;
    }
    SchemaError {
        path: err.path,
        message: format!(
            "unknown field(s): {}",
            unknown
                .iter()
                .map(|path| format!("`{path}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Remove one dotted path produced by [`unknown_field_paths`] from a
/// document; a numeric segment indexes into an array.
fn remove_path(value: &mut Value, path: &str) {
    let mut segments = path.split('.').peekable();
    let mut node = value;
    while let Some(segment) = segments.next() {
        if segments.peek().is_none() {
            if let Some(fields) = node.as_object_mut() {
                fields.remove(segment);
            }
            return;
        }
        node = match (node, segment.parse::<usize>()) {
            (Value::Array(items), Ok(index)) => match items.get_mut(index) {
                Some(item) => item,
                None => return,
            },
            (Value::Object(fields), _) => match fields.get_mut(segment) {
                Some(field) => field,
                None => return,
            },
            _ => return,
        };
    }
}

pub fn validate_rate_limit_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.rate_limit_policy, value)
}

pub fn validate_guardrail_attachment(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.guardrail_attachment, value)
}

pub fn validate_mcp_server(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.mcp_server, value)
}

pub fn validate_a2a_agent(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.a2a_agent, value)
}

pub fn validate_mcp_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.mcp_policy, value)
}

pub fn validate_oidc_provider(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.oidc_provider, value)
}

pub fn validate_claim_mapping(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.claim_mapping, value)
}

pub fn validate_passthrough_route(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.passthrough_route, value)
}

// ---- lenient variants (etcd snapshot loader only, issue #871) ----
//
// Unknown fields pass; every other constraint still applies. The loader
// pairs these with `serde_ignored` so tolerated fields are collected and
// reported as partially compatible rather than silently dropped.

pub fn validate_model_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.model, value)
}

pub fn validate_apikey_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.apikey, value)
}

pub fn validate_provider_key_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.provider_key, value)
}

pub fn validate_guardrail_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.guardrail, value)
}

pub fn validate_cache_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.cache_policy, value)
}

pub fn validate_pricing_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.pricing, value)
}

pub fn validate_team(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.team, value)
}

pub fn validate_team_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.team, value)
}

pub fn validate_user(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.user, value)
}

pub fn validate_user_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.user, value)
}

pub fn validate_budget(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.budget, value)
}

pub fn validate_budget_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.budget, value)
}

pub fn validate_budget_policy(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.budget_policy, value)
}

pub fn validate_budget_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.budget_policy, value)
}

pub fn validate_observability_exporter_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.observability_exporter, value)
}

pub fn validate_rate_limit_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.rate_limit_policy, value)
}

pub fn validate_guardrail_attachment_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.guardrail_attachment, value)
}

pub fn validate_mcp_server_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.mcp_server, value)
}

pub fn validate_a2a_agent_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.a2a_agent, value)
}

pub fn validate_mcp_policy_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.mcp_policy, value)
}

pub fn validate_oidc_provider_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.oidc_provider, value)
}

pub fn validate_claim_mapping_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.claim_mapping, value)
}

pub fn validate_passthrough_route_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.passthrough_route, value)
}

pub fn validate_mcp_auth_settings(value: &Value) -> Result<(), SchemaError> {
    validate(&SCHEMAS.mcp_auth_settings, value)
}

pub fn validate_mcp_auth_settings_lenient(value: &Value) -> Result<(), SchemaError> {
    validate(&LENIENT_SCHEMAS.mcp_auth_settings, value)
}

/// Build a resource's canonical JSON Schema from its struct via `schemars`,
/// the single source of field shapes and per-field constraints.
///
/// `nullable_options` controls schemars' `Option<T>` representation: `false`
/// keeps optional fields plain-but-absent (`type: string`), matching the wire
/// shape of resources that never receive an explicit `null` (cp-api omits
/// unset fields); `true` keeps the default nullable form (`type: [string,
/// null]`) for resources whose schema deliberately accepts `null` (e.g.
/// ApiKey `team_id`/`user_id`).
///
/// Both the runtime validators in [`Schemas::compile`] and the `dump-schema`
/// binary that emits `schemas/resources/*.json` build from these producers, so
/// the published schema and the enforced schema are the same object by
/// construction — no hand-maintained second copy to drift.
fn struct_root_schema<T: schemars::JsonSchema>(nullable_options: bool) -> Value {
    use schemars::gen::{SchemaGenerator, SchemaSettings};

    let settings = SchemaSettings::draft07().with(|s| {
        s.option_add_null_type = nullable_options;
    });
    let root = SchemaGenerator::new(settings).into_root_schema_for::<T>();
    serde_json::to_value(root).expect("resource schema serializes to JSON")
}

/// Canonical JSON Schema for the `model` resource: the [`Model`] struct plus
/// the one cross-field invariant `schemars` cannot express
/// ([`super::model::model_one_of`] — the direct/routing/ensemble XOR).
/// `strict` picks the write-path variant that additionally forbids the
/// per-kind dead knobs ([`super::model::model_one_of_strict`]); the
/// lenient read path keeps the base XOR so stored rows load (and strip)
/// rather than drop.
///
/// [`Model`]: crate::models::Model
pub fn model_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::Model>(false);
    let one_of = if strict {
        super::model::model_one_of_strict()
    } else {
        super::model::model_one_of()
    };
    schema
        .as_object_mut()
        .expect("model root schema is a JSON object")
        .insert("oneOf".to_string(), one_of);
    // `OnEmbeddingFailure` is `#[serde(untagged)]` with an object variant
    // (`{ "target": … }`): serde buffers untagged content and silently
    // swallows unknown fields inside it, invisible to the write path's
    // serde step and to `serde_ignored` alike. The schema closure is
    // therefore the write path's only guard — and, once the read pass
    // opens it, what `unknown_field_paths` reads to keep the loader's
    // tolerance from being silent.
    if let Some(any_of) = schema
        .get_mut("definitions")
        .and_then(|d| d.get_mut("OnEmbeddingFailure"))
        .and_then(|b| b.get_mut("anyOf"))
        .and_then(Value::as_array_mut)
    {
        for branch in any_of.iter_mut() {
            if branch.get("type").and_then(Value::as_str) == Some("object") {
                if let Some(obj) = branch.as_object_mut() {
                    obj.insert("additionalProperties".to_string(), json!(false));
                    require_name_or_id(obj, "target", "target_id");
                }
            }
        }
    }
    // Every place a model document points at ANOTHER model accepts the
    // reference as a name or as a resource id. Applied to both contracts:
    // these fields were required on the read path too, so relaxing only the
    // write path would leave a stored id-only reference dropping its row.
    apply_model_ref_alternatives(&mut schema);
    apply_effort_mapping_tokens(&mut schema, strict);
    schema
}

/// State `effort_mapping`'s reserved forms on both contracts: a `null` value
/// ("send this request with no effort field at all") and the empty-string
/// key that stands for a request setting no effort in the first place.
///
/// `schemars` renders a map from its value type alone, so it cannot say
/// that those two may not be combined — and `"": null` asks to remove a
/// field the request never set, a rule that can never do anything. Pinning
/// that one key to a string rejects the pair outright instead of storing a
/// rule nothing reads.
fn apply_effort_mapping_tokens(schema: &mut Value, strict: bool) {
    let node = schema
        .pointer_mut("/properties/effort_mapping")
        .and_then(Value::as_object_mut)
        .expect("model schema declares effort_mapping");
    // An empty target value is refused on the write path only. It asks to
    // send an effort the gateway itself reads back as "no effort set", so
    // it is another rule that can never mean what it says — but `minLength`
    // on the read schema would delete a stored row that carries one, and a
    // row is worth more than the knob. `minLength` ignores a `null`, so the
    // removal form is unaffected.
    let value_schema = if strict {
        json!({"type": ["string", "null"], "minLength": 1})
    } else {
        json!({"type": ["string", "null"]})
    };
    node.insert("additionalProperties".to_string(), value_schema);
    let mut not_set_key = json!({
        "description": "The entry for a request that sets no reasoning effort. Its value is sent upstream in place of the missing one, and may not be `null` — a request that sets no effort has no field to remove.",
        "type": "string"
    });
    if strict {
        not_set_key["minLength"] = json!(1);
    }
    node.insert("properties".to_string(), json!({"": not_set_key}));
}

/// Every `(type, name field, id field)` a model reference is written as.
///
/// One table, applied by [`apply_model_ref_alternatives`] to whatever
/// schema carries the type — the resource root schemas here, and the
/// standalone nested-type files `dump-schema` publishes beside them.
/// Without it those files would say a routing target requires no fields
/// at all, which is not the contract the enforced copy states.
///
/// The `kind: semantic` guardrail's embedder is not here: it lives in a
/// `oneOf` branch rather than a named type, and it is required on the
/// write path only (see [`guardrail_root_schema`]).
pub const MODEL_REF_TYPES: &[(&str, &str, &str)] = &[
    ("RoutingTarget", "model", "model_id"),
    ("PanelMember", "model", "model_id"),
    ("Judge", "model", "model_id"),
    ("SemanticRoute", "target", "target_id"),
    ("Semantic", "embedding_model", "embedding_model_id"),
    ("Semantic", "default", "default_id"),
    (
        "SemanticCacheConfig",
        "embedding_model",
        "embedding_model_id",
    ),
];

/// Every id-form model-reference FIELD, wherever it appears.
///
/// Distinct from [`MODEL_REF_TYPES`], which is keyed by the type carrying
/// the pair: two of these sit somewhere no named type covers — a cache
/// policy's `applies_to_model_id` on the resource root, and the
/// `kind: semantic` guardrail's `embedding_model_id` inside a `oneOf`
/// branch.
const MODEL_REF_ID_FIELDS: &[&str] = &[
    "model_id",
    "target_id",
    "embedding_model_id",
    "default_id",
    "applies_to_model_id",
];

/// Let every [`MODEL_REF_ID_FIELDS`] property accept an explicit `null`,
/// at any depth.
///
/// A producer that spells "no id here" as `null` rather than by omitting
/// the key must mean the same thing — the reference falls back to its
/// name — and it does at the type level, where serde reads `null` into
/// `None`. The schema is what decides whether serde ever sees the
/// document: these resources render `Option` WITHOUT the null type
/// (`struct_root_schema(false)`), so an explicit `null` would fail
/// validation and the loader would skip the whole row. `api_key`, which
/// renders with it, already accepts `null` on `allowed_model_ids` — this
/// keeps the id form answering to `null` the same way on every resource
/// rather than only on the one that happens to render nullably.
fn allow_null_on_model_ref_ids(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            if let Some(Value::Object(properties)) = map.get_mut("properties") {
                for field in MODEL_REF_ID_FIELDS {
                    let Some(Value::Object(property)) = properties.get_mut(*field) else {
                        continue;
                    };
                    // A property whose whole schema is a `type` is not a
                    // DECLARATION, it is the pin inside a requiredness
                    // clause ([`require_name_or_id`]), which exists to
                    // reject exactly the `null` this would let through.
                    // A real declaration always carries its description
                    // and length bound beside the type.
                    if property.len() == 1 {
                        continue;
                    }
                    if property.get("type") == Some(&json!("string")) {
                        property.insert("type".to_string(), json!(["string", "null"]));
                    }
                }
            }
            for child in map.values_mut() {
                allow_null_on_model_ref_ids(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                allow_null_on_model_ref_ids(item);
            }
        }
        _ => {}
    }
}

/// Turn every [`MODEL_REF_TYPES`] entry `schema` carries into a "name or
/// id" alternative — whether the type is the schema's ROOT (a standalone
/// nested-type file) or one of its `definitions`. Types the schema does
/// not carry are skipped. Also widens every id field to accept `null`
/// (see [`allow_null_on_model_ref_ids`]).
pub fn apply_model_ref_alternatives(schema: &mut Value) {
    allow_null_on_model_ref_ids(schema);
    let root_title = schema
        .get("title")
        .and_then(Value::as_str)
        .map(str::to_owned);
    for (type_name, name, id) in MODEL_REF_TYPES {
        if root_title.as_deref() == Some(*type_name) {
            if let Some(root) = schema.as_object_mut() {
                require_name_or_id(root, name, id);
            }
        }
        if let Some(node) = schema
            .pointer_mut(&format!("/definitions/{type_name}"))
            .and_then(Value::as_object_mut)
        {
            require_name_or_id(node, name, id);
        }
    }
    if root_title.as_deref() == Some("Semantic") {
        if let Some(root) = schema.as_object_mut() {
            split_semantic_modes(root);
        }
    }
    if let Some(node) = schema
        .pointer_mut("/definitions/Semantic")
        .and_then(Value::as_object_mut)
    {
        split_semantic_modes(node);
    }
}

/// State what each of a semantic router's two decision modes requires and
/// refuses. `schemars` renders the struct both modes share, so every
/// mode-specific field comes out optional; this puts the requirements back
/// behind an `if classifier` / `else`.
///
/// Embedding mode (no `classifier`) keeps exactly the contract it always
/// had: an embedding model under either spelling, `match`, and `examples`
/// on every route. The name-or-id clause for the embedding model, which
/// [`apply_model_ref_alternatives`] has just added unconditionally, is
/// moved into that branch.
///
/// Classifier mode refuses every embedding-only knob rather than ignoring
/// it — a knob that is accepted and never read looks configured — and
/// requires the `description` the decision model reads. No route name is
/// reserved: the decision model chooses among exactly the configured
/// routes, and a catch-all is a route the operator configures. An explicit
/// `null` `embedding_model_id` means "no id", as it does everywhere else,
/// so it is not refused.
///
/// Applied to both validator sets alike: a classifier row carrying an
/// embedding knob is not a row an older build wrote, so there is nothing
/// to keep loading.
fn split_semantic_modes(node: &mut serde_json::Map<String, Value>) {
    let embedder_clause = json!({
        "anyOf": [
            {"required": ["embedding_model"], "properties": {"embedding_model": {"type": "string"}}},
            {"required": ["embedding_model_id"], "properties": {"embedding_model_id": {"type": "string"}}},
        ]
    });
    if let Some(list) = node.get_mut("allOf").and_then(Value::as_array_mut) {
        list.retain(|clause| *clause != embedder_clause);
        if list.is_empty() {
            node.remove("allOf");
        }
    }
    let modes = json!({
        "if": {"required": ["classifier"], "properties": {"classifier": {"type": "object"}}},
        "then": {
            "not": {"anyOf": [
                {"required": ["embedding_model"]},
                {"required": ["embedding_model_id"], "properties": {"embedding_model_id": {"type": "string"}}},
                {"required": ["embedding_timeout_ms"]},
                {"required": ["on_embedding_failure"]},
                {"required": ["match"]}
            ]},
            "properties": {"routes": {"items": {
                "required": ["description"],
                "not": {"anyOf": [
                    {"required": ["examples"]},
                    {"required": ["threshold"]}
                ]}
            }}}
        },
        "else": {
            "allOf": [embedder_clause],
            "required": ["match"],
            "properties": {
                "match": {"type": "object"},
                "routes": {"items": {"required": ["examples"]}}
            }
        }
    });
    match node.get_mut("allOf").and_then(Value::as_array_mut) {
        Some(list) => list.push(modes),
        None => {
            node.insert("allOf".to_string(), json!([modes]));
        }
    }
}

/// Canonical JSON Schema for the `api_key` resource, derived from the
/// [`ApiKey`](crate::models::ApiKey) struct. Uses the default nullable
/// `Option` representation so `team_id`/`user_id` keep accepting an explicit
/// `null` (cp-api sends `null` to clear team/owner), matching the resource's
/// wire contract.
pub fn apikey_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::ApiKey>(true);
    if strict {
        super::tags::constrain_tags_property(&mut schema);
        require_mcp_tool_ref(&mut schema);
        let access = schema
            .pointer_mut("/definitions/McpAccess")
            .expect("api_key schema defines McpAccess");
        require_property(access, "allow");
        insert_all_of(access, vec![require_name_form_beside_ids("deny", "array")]);
        insert_all_of(
            &mut schema,
            vec![require_name_form_beside_ids("mcp_rate_limits", "object")],
        );
    }
    schema
}

/// The write-path shape of one [`McpToolRef`](crate::models::McpToolRef)
/// entry: both halves present and non-empty.
///
/// It lives here rather than on the type because the runtime loader must
/// keep DESERIALIZING a malformed entry — a row it cannot deserialize is
/// skipped whole, and for an `api_key` that means the key stops
/// authenticating every kind of traffic rather than merely losing MCP
/// access. The write path still refuses to guess.
fn require_mcp_tool_ref(schema: &mut Value) {
    let Some(def) = schema.pointer_mut("/definitions/McpToolRef") else {
        return;
    };
    for field in ["server_id", "tool"] {
        require_property(def, field);
        if let Some(property) = def.pointer_mut(&format!("/properties/{field}")) {
            let property = property
                .as_object_mut()
                .expect("McpToolRef property is a JSON object");
            property.insert("minLength".to_string(), json!(1));
            // The `#[serde(default)]` the loader needs renders as
            // `default: ""`, which beside `minLength: 1` is a value this
            // very schema refuses — a form generator that honours defaults
            // would pre-fill a field and then fail to save it. The lenient
            // set keeps the annotation, where it is the truth about what
            // the loader does with an omitted half.
            property.remove("default");
        }
    }
}

/// A subschema requiring `<name_field>` whenever the id spelling that
/// shadows it, `<name_field>_ids` (or `<name_field>_by_id` for a map), is
/// written as a real value.
///
/// The id spelling is invisible to a gateway one release behind the
/// control plane, and the name spelling is the only thing such a gateway
/// can read. Left optional, a control plane could write a deny — or a
/// per-server limit — that simply does not exist on that gateway for the
/// length of the upgrade window: a restriction failing OPEN, silently.
/// Requiring the pair keeps the older reading conservative and unchanged,
/// the same reason `allow` is required outright.
///
/// The `type` guard matters: `required` alone would also fire on an
/// explicit `null`, which means the same as omitting the field.
fn require_name_form_beside_ids(name_field: &str, id_type: &str) -> Value {
    let id_field = match id_type {
        "object" => format!("{name_field}_by_id"),
        _ => format!("{name_field}_ids"),
    };
    json!({
        "if": {
            "required": [id_field],
            "properties": { id_field: { "type": id_type } }
        },
        "then": { "required": [name_field] }
    })
}

/// Append `subschemas` to a schema node's `allOf`, creating it when absent.
/// Never overwrites: a producer may inject more than one overlay, and
/// `close_unknown_fields` deliberately does not descend into them.
fn insert_all_of(schema: &mut Value, subschemas: Vec<Value>) {
    let obj = schema
        .as_object_mut()
        .expect("schema fragment is a JSON object");
    match obj.get_mut("allOf").and_then(Value::as_array_mut) {
        Some(list) => list.extend(subschemas),
        None => {
            obj.insert("allOf".to_string(), Value::Array(subschemas));
        }
    }
}

/// Add `name` to a schema object's `required` list, creating the list
/// when absent. Used for fields the WRITE path must see spelled out
/// while the runtime loader defaults them — a stale row has to keep
/// loading, but a new one must not acquire its meaning by omission.
fn require_property(schema: &mut Value, name: &str) {
    let obj = schema
        .as_object_mut()
        .expect("schema fragment is a JSON object");
    match obj.get_mut("required").and_then(Value::as_array_mut) {
        Some(list) => {
            if !list.iter().any(|v| v.as_str() == Some(name)) {
                list.push(json!(name));
            }
        }
        None => {
            obj.insert("required".to_string(), json!([name]));
        }
    }
}

/// [`require_property`] for a `oneOf` branch already borrowed as its object
/// map.
fn require_branch_property(branch: &mut serde_json::Map<String, Value>, name: &str) {
    match branch.get_mut("required").and_then(Value::as_array_mut) {
        Some(list) => {
            if !list.iter().any(|v| v.as_str() == Some(name)) {
                list.push(json!(name));
            }
        }
        None => {
            branch.insert("required".to_string(), json!([name]));
        }
    }
}

/// Turn a required model-reference field into a "name **or** id" pair.
///
/// Every document that points at a Model may name it by display name or by
/// resource id ([`crate::models::resolve_model_ref`]). Requiredness moves
/// off the name alone and onto the alternative: `name` is dropped from
/// `required` and an `allOf` member `{"anyOf": [{"required": [name]},
/// {"required": [id]}]}` is added, so a document naming the model either
/// way validates while one naming it NEITHER way is rejected exactly as a
/// missing name was.
///
/// Appends to `allOf` rather than replacing it — the `semantic` guardrail
/// branch already carries threshold rules there, and one object can need
/// two alternatives (a semantic router names both an embedding model and a
/// default).
fn require_name_or_id(node: &mut serde_json::Map<String, Value>, name: &str, id: &str) {
    if let Some(list) = node.get_mut("required").and_then(Value::as_array_mut) {
        list.retain(|v| v.as_str() != Some(name));
        if list.is_empty() {
            node.remove("required");
        }
    }
    // Each branch pins its field to a STRING, not merely to being
    // present: `required` in JSON Schema is satisfied by a key whose
    // value is `null`, and the id fields accept `null` (see
    // `allow_null_on_model_ref_ids`). Without the type, `{"model_id":
    // null}` — which names no model at all — would validate.
    let clause = json!({
        "anyOf": [
            {"required": [name], "properties": {name: {"type": "string"}}},
            {"required": [id], "properties": {id: {"type": "string"}}},
        ]
    });
    match node.get_mut("allOf").and_then(Value::as_array_mut) {
        Some(list) => list.push(clause),
        None => {
            node.insert("allOf".to_string(), json!([clause]));
        }
    }
}

/// Canonical JSON Schema for the `provider_key` resource, derived from the
/// [`ProviderKey`](crate::models::ProviderKey) struct. Uses the nullable
/// `Option` representation (`true`): `TelemetryTags` carries fields cp-api
/// sends as explicit `null` (`branded_provider`/`pk_label`/`byo_label`), and
/// keeping all optionals nullable matches the resource's wire contract.
/// The credential is accepted under both its canonical name `api_key` and
/// its former name `secret` (see [`accept_renamed_field`]).
pub fn provider_key_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::ProviderKey>(true);
    accept_renamed_field(
        &mut schema,
        "api_key",
        "secret",
        "Accepted as an alternative spelling of `api_key`. \
         Provide the credential under exactly one of the two names.",
    );
    // `schemars` annotates `IpAddr` with `format: "ip"`, which nothing
    // validates: `format` is an annotation in draft-07 and the compiled
    // validators do not opt into checking it. Without a constraint the
    // gate passes a hostname through and the row then dies at
    // deserialization — where the whole Provider Key is skipped, taking
    // every Model that references it with it. This charset is a superset
    // of every address `IpAddr` parses, so it rejects nothing valid; what
    // it catches is the mistake operators actually make, a hostname or a
    // URL written where the address goes. The exact grammar (octet
    // ranges, group counts) stays with the decoder.
    //
    // `minItems` because an empty list is a written override that
    // overrides nothing — the field is omitted to mean "resolve normally".
    // Duplicates are deliberately allowed: a repeated address costs one
    // wasted connect attempt and nothing else, and leaving it out is one
    // fewer rule for the control plane to mirror exactly.
    let resolve_addresses = schema
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .expect("provider_key schema has properties")
        .get_mut("resolve_addresses")
        .and_then(Value::as_object_mut)
        .expect("provider_key schema declares resolve_addresses");
    resolve_addresses.insert("minItems".to_string(), json!(1));
    resolve_addresses
        .get_mut("items")
        .and_then(Value::as_object_mut)
        .expect("resolve_addresses declares its item schema")
        .insert("pattern".to_string(), json!("^[0-9A-Fa-f:.]+$"));
    schema
}

/// Mirror a struct field's `#[serde(alias = "…")]` in the generated schema.
///
/// `schemars` does not emit serde aliases, so a naively generated schema
/// would list only the canonical name and — with `additionalProperties:
/// false` — reject every stored document that still uses the former one at
/// the snapshot loader's schema gate. This transform makes the generated
/// schema accept both spellings:
///
/// - the former name is declared as a property with the same shape as the
///   canonical one (so `minLength` and type constraints keep applying);
/// - the canonical name is removed from `required` and requiredness becomes
///   a top-level `anyOf` of the two single-field `required` forms — at
///   least one spelling must be present;
/// - `additionalProperties: false` stays intact, so unknown fields are
///   still rejected.
///
/// A document carrying **both** spellings passes this schema and is then
/// rejected by serde's duplicate-field check at deserialize (both names map
/// to the same field), so the ambiguity never loads.
fn accept_renamed_field(schema: &mut Value, canonical: &str, former: &str, note: &str) {
    let obj = schema
        .as_object_mut()
        .expect("resource root schema is a JSON object");
    assert!(
        !obj.contains_key("anyOf"),
        "top-level anyOf already in use; compose the rename acceptance with allOf instead"
    );

    let properties = obj
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .expect("resource root schema has properties");
    let mut former_schema = properties
        .get(canonical)
        .unwrap_or_else(|| panic!("schema property `{canonical}` exists"))
        .clone();
    if let Some(former_obj) = former_schema.as_object_mut() {
        former_obj.insert("description".to_string(), Value::String(note.to_string()));
    }
    properties.insert(former.to_string(), former_schema);

    if let Some(Value::Array(required)) = obj.get_mut("required") {
        required.retain(|v| v.as_str() != Some(canonical));
    }
    // The branch titles label the two spellings in rendered references
    // (reference UIs use `title` for `anyOf` tab labels).
    obj.insert(
        "anyOf".to_string(),
        json!([
            { "title": canonical, "required": [canonical] },
            { "title": former, "required": [former] },
        ]),
    );
}

/// Canonical JSON Schema for the `mcp_server` resource, derived from the
/// [`McpServer`](crate::models::McpServer) struct. Uses the nullable `Option`
/// representation (`true`) so the optional fields (`secret`, `client_id`,
/// `token_url`, `scopes`, `timeout_ms`) accept an explicit `null` as well as
/// being absent, matching the resource's wire contract. The `transport` /
/// `auth_type` closed sets come from the
/// [`McpTransport`](crate::models::McpTransport) /
/// [`McpAuthType`](crate::models::McpAuthType) enums. The per-`auth_type`
/// credential coupling, and the openapi-only `spec`/`api_key_header` fields, are
/// injected here as an `allOf` of `if`/`then` subschemas (see
/// [`super::mcp_server::mcp_server_credential_coupling`]) so every configuration
/// path enforces them. The label
/// is accepted under both its canonical name `name` and its former name
/// `display_name` (see [`accept_renamed_field`]).
///
/// `strict` additionally forbids a `*` in the label
/// ([`NAME_PATTERN_STRICT`](super::mcp_server::NAME_PATTERN_STRICT), whose
/// doc has the mechanism): the name is pasted into the
/// `<server>__<tool>` glob patterns every name-form MCP grant, deny and
/// anonymous ceiling is written as, and a `*` in it makes them either
/// wider than written (`gh*__read` also covers `ghost__read`) or empty
/// (`gh*__*` carries two `*`, which matches nothing). The read schema is
/// deliberately left alone: a stored row that already carries a `*` must
/// keep loading on every gateway, since a read-path tightening drops the
/// row instead of the character.
pub fn mcp_server_root_schema(strict: bool) -> Value {
    let mut schema = struct_root_schema::<crate::models::McpServer>(true);
    schema
        .as_object_mut()
        .expect("mcp server root schema is a JSON object")
        .insert(
            "allOf".to_string(),
            super::mcp_server::mcp_server_credential_coupling(),
        );
    if strict {
        // Applied BEFORE the rename acceptance below, which copies this
        // property to `display_name` — the two spellings of one label
        // cannot enforce different patterns.
        let name = schema
            .pointer_mut("/properties/name")
            .and_then(Value::as_object_mut)
            .expect("mcp server schema declares `name`");
        name.insert(
            "pattern".to_string(),
            json!(super::mcp_server::NAME_PATTERN_STRICT),
        );
    }
    accept_renamed_field(
        &mut schema,
        "name",
        "display_name",
        "Accepted as an alternative spelling of `name`. \
         Provide the label under exactly one of the two names.",
    );
    if let Some(Value::Object(defs)) = schema.get_mut("definitions") {
        title_single_value_enum_variants(
            defs,
            "McpAuthType",
            &[
                ("none", "No authentication"),
                ("bearer", "Bearer token"),
                ("api_key", "API key"),
                ("oauth2", "OAuth 2.0 client credentials"),
                ("oauth_delegate", "Delegated OAuth (caller's own token)"),
                (
                    "oauth2_token_exchange",
                    "OAuth 2.0 token exchange on behalf of the caller",
                ),
            ],
        );
        title_single_value_enum_variants(
            defs,
            "McpTokenExchangeProfile",
            &[("entra_obo", "Microsoft Entra ID On-Behalf-Of")],
        );
        title_single_value_enum_variants(
            defs,
            "McpTransport",
            &[("streamable_http", "Streamable HTTP")],
        );
        title_single_value_enum_variants(
            defs,
            "McpServerType",
            &[
                ("mcp", "Upstream MCP server"),
                ("openapi", "REST API described by an OpenAPI document"),
            ],
        );
    }
    schema
}

/// Canonical JSON Schema for the `a2a_agent` resource, derived from the
/// [`A2aAgent`](crate::models::A2aAgent) struct. The label is accepted under
/// both its canonical name `name` and its former name `display_name` (see
/// [`accept_renamed_field`]).
pub fn a2a_agent_root_schema() -> Value {
    let mut schema = struct_root_schema::<crate::models::A2aAgent>(true);
    schema
        .as_object_mut()
        .expect("a2a agent root schema is a JSON object")
        .insert(
            "allOf".to_string(),
            super::a2a_agent::a2a_agent_credential_coupling(),
        );
    accept_renamed_field(
        &mut schema,
        "name",
        "display_name",
        "Accepted as an alternative spelling of `name`. \
         Provide the label under exactly one of the two names.",
    );
    if let Some(Value::Object(defs)) = schema.get_mut("definitions") {
        title_single_value_enum_variants(
            defs,
            "A2aAuthType",
            &[
                ("none", "No authentication"),
                ("bearer", "Bearer token"),
                ("api_key", "API key"),
            ],
        );
        title_single_value_enum_variants(
            defs,
            "A2aProtocolVersion",
            &[("1.0", "A2A 1.0"), ("0.3", "A2A 0.3")],
        );
    }
    schema
}

fn title_single_value_enum_variants(
    defs: &mut serde_json::Map<String, Value>,
    schema_name: &str,
    titles: &[(&str, &str)],
) {
    let Some(Value::Array(branches)) = defs.get_mut(schema_name).and_then(|d| d.get_mut("oneOf"))
    else {
        return;
