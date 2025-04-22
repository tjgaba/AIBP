//! Structured outputs: the parts every provider bridge translating an
//! OpenAI `response_format` needs to agree on.
//!
//! Providers reach JSON by two different routes and the gateway uses
//! both. Where the upstream has a native schema control (Anthropic's
//! `output_config.format`, Bedrock Converse's `outputConfig.textFormat`,
//! Gemini's `responseJsonSchema`) the schema goes straight onto the
//! wire. Where it does not, the schema rides a **synthetic tool** the
//! model is asked to call — [`JSON_TOOL_NAME`] — whose input *is* the
//! answer. The tool route needs the same two translations on the way
//! back everywhere it is used, so they live here rather than in one
//! provider crate: [`unwrap_json_tool_call`] turns the call back into
//! content, and [`response_into_fake_stream_chunks`] renders the
//! completed response as a stream, because a tool call cannot be
//! streamed before it is complete.
//!
//! [`seal_object_schemas`] and [`close_object_schemas`] are the two
//! schema normalisations these paths need; they differ only in whether
//! every declared property is forced into `required`.

use crate::chat::{ChatChunk, ChatDelta, ChatResponse, FinishReason, Role};

/// Name of the synthetic tool the tool route asks the model to call.
/// The response decoder recognises it by this name to translate the
/// call back into plain JSON content, so the two sides must agree.
pub const JSON_TOOL_NAME: &str = "json_tool_call";

/// Description carried on the synthetic tool.
pub const JSON_TOOL_DESCRIPTION: &str =
    "Respond by calling this tool with your answer as JSON matching its input schema.";

/// Pull the JSON schema out of an OpenAI `response_format`, verbatim.
///
/// Returns `None` for anything that is not a `json_schema` carrying a
/// non-null schema — `{"type":"json_object"}` and `{"type":"text"}`
/// included, neither of which names a schema to translate.
pub fn json_schema_from_response_format(
    response_format: &serde_json::Value,
) -> Option<serde_json::Value> {
    if response_format.get("type").and_then(|t| t.as_str())? != "json_schema" {
        return None;
    }
    response_format
        .get("json_schema")?
        .get("schema")
        .filter(|s| !s.is_null())
        .cloned()
}

/// Recursively set `additionalProperties: false` on every object schema,
/// leaving `required` exactly as the caller wrote it.
///
/// This is what Anthropic and Bedrock require: both reject an object
/// that does not close, and both list `required` as an ordinary,
/// optional JSON Schema keyword — a property left out of it stays
/// optional and simply sorts after the required ones in the output.
/// Forcing every property into `required` would silently promote a
/// caller's optional field to mandatory, which changes what the model
/// is allowed to answer.
pub fn seal_object_schemas(schema: &mut serde_json::Value) {
    walk_object_schemas(schema, false);
}

/// Recursively make every object schema satisfy OpenAI **strict** mode:
/// `additionalProperties: false`, and every declared property listed in
/// `required`. Strict mode defines optionality through a nullable type
/// rather than through `required`, so the promotion is part of the
/// contract there — unlike [`seal_object_schemas`].
pub fn close_object_schemas(schema: &mut serde_json::Value) {
    walk_object_schemas(schema, true);
}

/// Every member of a schema object that itself holds a schema, or a
/// collection of them.
///
/// Both walkers in this module run off this one list. They used to carry
/// their own, which is how they came to disagree and how each came to
/// miss the applicator keywords entirely: a `maximum` under an
/// `if`/`then` branch stayed on the wire, and the object a
/// `Dict[str, Model]` field compiles to — `additionalProperties` in its
/// schema form — was never sealed.
///
/// Three member shapes are handled: a map whose *values* are schemas
/// (`properties`, `$defs`, `patternProperties`, `dependentSchemas`), a
/// list of schemas (`anyOf`, `prefixItems`), and a single schema
/// (`items`, `not`, `contains`, …) — with `items` also taking the
/// draft-07 tuple form, so both shapes are tried for every one of those.
/// A map's keys are never schemas and never keywords: they are names the
/// caller chose.
fn for_each_subschema(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    visit: &mut impl FnMut(&mut serde_json::Value),
) {
    const SCHEMA_MAPS: &[&str] = &[
        "properties",
        "patternProperties",
        "dependentSchemas",
        "$defs",
        "definitions",
    ];
    const SCHEMA_LISTS: &[&str] = &["anyOf", "oneOf", "allOf", "prefixItems"];
    const SCHEMA_VALUES: &[&str] = &[
        "items",
        "not",
        "if",
        "then",
        "else",
        "contains",
        "propertyNames",
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
    ];

    for key in SCHEMA_MAPS {
        if let Some(entries) = obj.get_mut(*key).and_then(|m| m.as_object_mut()) {
            for entry in entries.values_mut() {
                visit(entry);
            }
        }
    }
    for key in SCHEMA_LISTS {
        if let Some(entries) = obj.get_mut(*key).and_then(|l| l.as_array_mut()) {
            for entry in entries {
                visit(entry);
            }
        }
    }
    for key in SCHEMA_VALUES {
        match obj.get_mut(*key) {
            // The tuple form of `items`.
            Some(serde_json::Value::Array(entries)) => {
                for entry in entries {
                    visit(entry);
                }
            }
            // `additionalProperties: false` and friends are booleans,
            // not schemas.
            Some(value) if value.is_object() => visit(value),
            _ => {}
        }
    }
}

/// Whether a schema node describes an object and therefore has to be
/// sealed. `type` is not always the bare string `"object"`: the
/// canonical strict-mode spelling of an optional nested object is the
/// union `["object", "null"]`, and a node carrying `properties` with no
/// `type` at all is still an object schema. Missing either leaves that
/// node — and everything under it, since the walk would not recurse —
/// open, which the providers that require sealing reject outright.
fn is_object_schema(obj: &serde_json::Map<String, serde_json::Value>) -> bool {
    match obj.get("type") {
        Some(serde_json::Value::String(ty)) => ty == "object",
        Some(serde_json::Value::Array(types)) => types.iter().any(|t| t.as_str() == Some("object")),
        // No `type`, but `properties` can only describe an object.
        None => obj.contains_key("properties"),
        _ => false,
    }
}

fn walk_object_schemas(schema: &mut serde_json::Value, require_every_property: bool) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    if is_object_schema(obj) {
        if let Some(properties) = obj.get("properties").and_then(|p| p.as_object()) {
            let required: Vec<serde_json::Value> =
                properties.keys().map(|k| k.as_str().into()).collect();
            obj.insert("additionalProperties".to_string(), false.into());
            if require_every_property {
                obj.insert("required".to_string(), required.into());
            }
        }
    }
    for_each_subschema(obj, &mut |sub| {
        walk_object_schemas(sub, require_every_property)
    });
}

/// The subset of JSON Schema one provider's constrained decoder accepts.
///
/// Every provider that compiles a schema into a decoding grammar
/// supports only a subset of JSON Schema and returns a 400 for anything
/// outside it — so a schema that worked against an OpenAI upstream
/// fails outright once the gateway starts forwarding it. Rather than
/// hand that error to a caller who did nothing wrong, each edge narrows
/// the schema to what its provider takes, and says in the schema itself
/// what it had to drop.
pub struct SchemaLimits {
    /// Scalar constraint keywords the provider rejects. Each is removed
    /// and recorded in that node's `description`, so the constraint is
    /// still stated to the model even though it is no longer enforced by
    /// the decoder.
    pub noted_constraints: &'static [&'static str],
    /// Keywords the provider rejects that say nothing a sentence can
    /// carry — structural combinators and applicators. Removed quietly.
    pub dropped_keywords: &'static [&'static str],
    /// `minItems` values the provider accepts. `None` = all of them.
    pub allowed_min_items: Option<&'static [u64]>,
    /// Rewrite `oneOf` into `anyOf`. The providers here document
    /// `anyOf` and not `oneOf`; for constraining *output* the
    /// difference (exactly-one vs at-least-one) does not bind, since a
    /// document the model produces matches whichever branch it followed.
    /// Renaming keeps the alternatives, which dropping would not.
    pub relax_one_of: bool,
    /// Inline internal `$ref`s and remove the definition blocks they
    /// point at. For providers whose schema dialect has no `$ref` at
    /// all; the ones that document internal references keep theirs.
    pub inline_internal_refs: bool,
}

/// What Anthropic's structured outputs accept, per the "JSON Schema
/// limitations" section of their structured-outputs guide. Bedrock
/// documents the same subset for both its Converse `outputConfig` and
/// the Anthropic Messages `/invoke` body, so both edges use this.
///
/// Internal `$ref` / `$defs` / `definitions` are supported by both and
/// are left in place. Recursive schemas and external `$ref`s are not,
/// and nothing this can do would make them legal, so they are left for
/// the upstream to reject.
pub const ANTHROPIC_SCHEMA_LIMITS: SchemaLimits = SchemaLimits {
    noted_constraints: &[
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "maxItems",
        "uniqueItems",
    ],
    dropped_keywords: &[],
    allowed_min_items: Some(&[0, 1]),
    relax_one_of: true,
    inline_internal_refs: false,
};

/// What Gemini's older `responseSchema` dialect accepts. It is an
/// OpenAPI 3.0 `Schema` object, not JSON Schema: unknown members are
/// rejected by name, there is no `$ref`, and the applicator keywords
/// have no equivalent. Numeric and string bounds *are* part of that
/// dialect, so unlike Anthropic they survive.
pub const GEMINI_OPENAPI_SCHEMA_LIMITS: SchemaLimits = SchemaLimits {
    noted_constraints: &[
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "uniqueItems",
    ],
    // Everything the `Schema` type has no member for, taken from
    // Google's own discovery document rather than from prose:
    // `GET https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta`,
    // whose `schemas.Schema.properties` is exactly `anyOf`, `default`,
    // `description`, `enum`, `example`, `format`, `items`, `maxItems`,
    // `maxLength`, `maxProperties`, `maximum`, `minItems`, `minLength`,
    // `minProperties`, `minimum`, `nullable`, `pattern`, `properties`,
    // `propertyOrdering`, `required`, `title`, `type`. Anything else is
    // rejected by name, so it cannot simply ride along.
    dropped_keywords: &[
        "additionalProperties",
        "allOf",
        "not",
        "if",
        "then",
        "else",
        "const",
        "contains",
        "patternProperties",
        "prefixItems",
        "propertyNames",
        "dependentSchemas",
        "dependentRequired",
        "unevaluatedProperties",
        "unevaluatedItems",
        "readOnly",
        "writeOnly",
        "deprecated",
        "contentEncoding",
        "contentMediaType",
        "$schema",
        "$id",
        "$comment",
        "$anchor",
    ],
    allowed_min_items: None,
    relax_one_of: true,
    inline_internal_refs: true,
};

/// Narrow `schema` to what `limits` says the provider accepts.
pub fn apply_schema_limits(schema: &mut serde_json::Value, limits: &SchemaLimits) {
    if limits.inline_internal_refs {
        inline_internal_refs(schema);
    }
    narrow_schema_node(schema, limits);
}

fn narrow_schema_node(schema: &mut serde_json::Value, limits: &SchemaLimits) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };

    // Collect the constraints being removed in the order they are
    // declared on the limits, so the note reads the same every time.
    let mut notes: Vec<String> = Vec::new();
    for key in limits.noted_constraints {
        if let Some(value) = obj.remove(*key) {
            notes.push(format!("{key}: {}", render_constraint(&value)));
        }
    }
    if let Some(allowed) = limits.allowed_min_items {
        let out_of_range = obj
            .get("minItems")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|v| !allowed.contains(&v));
        if out_of_range {
            if let Some(value) = obj.remove("minItems") {
                notes.push(format!("minItems: {}", render_constraint(&value)));
            }
        }
    }
    if !notes.is_empty() {
        let note = notes.join(", ");
        let merged = match obj.get("description").and_then(|d| d.as_str()) {
            Some(existing) if !existing.is_empty() => format!("{existing} ({note})"),
            _ => note,
        };
        obj.insert("description".to_string(), merged.into());
    }

    for key in limits.dropped_keywords {
        obj.remove(*key);
    }
    if limits.relax_one_of {
        if let Some(branches) = obj.remove("oneOf") {
            obj.entry("anyOf").or_insert(branches);
        }
    }

    // Every position that holds a schema, from the one list both walkers
    // read. A blind walk over the members would read the keys of
    // `properties` as keywords, so a caller whose document has a field
