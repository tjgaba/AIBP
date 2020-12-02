//! OpenAPI-to-MCP tool generation for `type: openapi` MCP servers.
//!
//! Each `paths` operation becomes one tool: the tool name is the sanitized
//! `operationId` (fallback `<method>_<path>`), path/query parameters become
//! top-level schema properties, and a JSON request body becomes a single
//! `body` property. Local `$ref`s are resolved (bounded) so referenced
//! schemas keep their shape.
//!
//! This lives in the core crate, not beside the bridge that executes the
//! tools, so the resource loaders (file source, etcd, `aibp validate`) judge
//! a document with the very walk the runtime serves tools from.

use std::collections::HashSet;

use serde_json::{json, Map, Value};

/// Tool names must survive every major LLM provider's `^[a-zA-Z0-9_-]+$`
/// name check; 128 is the most restrictive cap.
pub const TOOL_NAME_MAX_LEN: usize = 128;

/// HTTP methods that map to tools, in generation order.
const METHODS: [&str; 5] = ["get", "post", "put", "delete", "patch"];

/// `$ref` inlining bounds, per operation: a cyclic or pathologically nested
/// schema degrades to `{}` (schema "anything") instead of recursing forever
/// or exploding the inlined size.
const MAX_REF_DEPTH: usize = 16;
const MAX_REF_EXPANSIONS: usize = 256;

/// One OpenAPI operation, resolved into a callable tool.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// Lowercase HTTP method.
    pub method: String,
    /// The path template as written in the spec, e.g. `/items/{id}`.
    pub path: String,
    pub path_params: Vec<String>,
    pub query_params: Vec<String>,
    pub has_body: bool,
}

/// Map an `operationId` (or fallback) to a provider-safe tool name:
/// lowercase, any character outside `[a-zA-Z0-9_-]` replaced with `_`,
/// capped at [`TOOL_NAME_MAX_LEN`].
pub fn sanitize_tool_name(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(TOOL_NAME_MAX_LEN)
        .collect()
}

/// The load-time verdict on a `type: openapi` server's document: an error
/// when the gateway would serve no tools from it — no usable `paths`, or no
/// operation it can turn into a tool. Collisions are not an error: they
/// load, and every colliding operation stays callable under its suffix.
pub fn check_spec_yields_tools(spec: &Value) -> Result<(), String> {
    let generation = generate(spec)?;
    if !generation.tools.is_empty() {
        return Ok(());
    }
    let mut message =
        "openapi spec has no operations that can become tools (methods get/post/put/delete/patch)"
            .to_string();
    if !generation.skipped.is_empty() {
        message.push_str(&format!(
            "; skipped operations without an application/json request body: {}",
            generation.skipped.join(", ")
        ));
    }
    Err(message)
}

/// Outcome of walking a spec: the tools plus the anomalies a load or
/// `aibp validate` reports.
pub struct Generation {
    pub tools: Vec<GeneratedTool>,
    /// Base names that collided after sanitization (each listed once).
    /// Every colliding operation is still generated, under a `_2` / `_3` …
    /// suffix.
    pub duplicates: Vec<String>,
    /// `<METHOD> <path>` of operations skipped for an unsupported body.
    pub skipped: Vec<String>,
}

/// Generate the tool set from an OpenAPI 3.x document.
///
/// Anomalies inside a single operation (a request body without an
/// `application/json` variant, an unresolvable parameter ref) skip or degrade
/// that operation only; the error path is reserved for a document that has no
/// usable `paths` object at all.
pub fn generate(spec: &Value) -> Result<Generation, String> {
    let paths = spec
        .get("paths")
        .and_then(Value::as_object)
        .ok_or_else(|| "openapi spec has no `paths` object".to_string())?;

