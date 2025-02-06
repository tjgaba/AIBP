//! Standalone file-based resource source (`resources_file` in
//! config.yaml).
//!
//! Loads every dynamic resource — provider keys, models, API keys,
//! guardrails and their attachments, MCP servers, A2A agents, cache
//! policies, observability exporters, rate-limit policies — from one YAML
//! file instead of etcd, so a single container can run fully
//! declaratively.
//!
//! Pipeline (identical for boot, SIGHUP reload, and `aibp validate`):
//!
//! ```text
//! read file → YAML parse → ${VAR} interpolation (string scalars)
//!   → per-entry JSON documents → file sugar desugared
//!   → canonical JSON-Schema validation (same validators as the etcd path)
//!   → typed serde models → cross-reference checks → AibpSnapshot
//! ```
//!
//! Errors are collected across the whole file — every load problem is
//! reported together with kind / entry / field context, instead of
//! failing on the first one. (Within a single entry, interpolation /
//! shape problems report the first offending field; aggregation is
//! per-entry and across entries.)
//!
//! File format v1 (`_format_version: "1"`, mandatory):
//! - fourteen top-level collection keys, each a sequence of maps, named
//!   by the plural resource kind; unknown top-level keys are load errors.
//! - after desugaring, every entry must be exactly a canonical resource
//!   document (`schemas/resources/*.schema.json`) — the file source
//!   never relaxes the canonical schemas.
//! - entries carry no `id`: ids are derived deterministically
//!   (UUIDv5 of `"<kind>/<identity>"`, see
//!   [`desugar::FILE_RESOURCE_NAMESPACE`]) and identities must be
//!   unique per kind.
//! - cross-collection references are written as the identity the target
//!   collection is keyed by, and desugaring rewrites them to derived ids
//!   — including a guardrail attachment's `guardrail_id` and `scope_id`.
//!   A guardrail with no attachment is not an error: its scope target may
//!   simply be gone, and a guardrail's scope is its attachments and
//!   nothing else, so it governs nothing until something attaches it.

mod desugar;
mod status;
mod yaml;

pub use desugar::{derive_id, FILE_RESOURCE_NAMESPACE};
pub use status::load_resources_file_tracked;

use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use yaml_rust2::{Yaml, YamlLoader};

use crate::models::{
    validate_a2a_agent, validate_apikey, validate_cache_policy, validate_claim_mapping,
    validate_guardrail, validate_guardrail_attachment, validate_mcp_auth_settings,
    validate_mcp_server, validate_model, validate_observability_exporter, validate_oidc_provider,
    validate_passthrough_route, validate_provider_key, validate_rate_limit_policy, A2aAgent,
    ApiKey, CachePolicy, ClaimMapping, Guardrail, GuardrailAttachment, McpAuthSettings, McpServer,
    Model, ObservabilityExporter, OidcProvider, PassthroughRoute, ProviderKey, RateLimitPolicy,
    SchemaError,
};
use crate::resource::ResourceEntry;
use crate::AibpSnapshot;

use desugar::{IdentityField, IdentityMaps};
use yaml::EnvLookup;

/// One load problem, with enough context to fix it: the entry scope
/// (`models[2] ("gpt-4o")`, or `(file)` for file-level problems) and a
/// message that names the offending field where applicable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadError {
    pub scope: String,
    pub message: String,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.scope, self.message)
    }
}

/// Aggregated load failure: every error found across the whole file.
#[derive(Debug)]
pub struct FileSourceErrors {
    /// The file the errors refer to, as given by the caller.
    pub file: String,
    pub errors: Vec<LoadError>,
}

impl std::fmt::Display for FileSourceErrors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "resources file {}: {} error(s):",
            self.file,
            self.errors.len()
        )?;
        for e in &self.errors {
            writeln!(f, "  - {e}")?;
        }
        Ok(())
    }
}

impl std::error::Error for FileSourceErrors {}

/// The supported format version. A missing or unrecognized
/// `_format_version` is a load error, so future format revisions can
/// change semantics without silently misreading old gateways' files.
const SUPPORTED_FORMAT_VERSION: &str = "1";

/// True when a URL embeds a credential-bearing query parameter, which must
/// not sit in a public JWKS endpoint. String-scanned rather than
/// URL-parsed to avoid pulling a URL crate into `aibp-core`.
pub(crate) fn url_has_credentials(url: &str) -> bool {
    if let Some((_, query)) = url.split_once('?') {
        let query = query.split('#').next().unwrap_or(query);
        for pair in query.split('&') {
            let key = pair.split('=').next().unwrap_or(pair).to_ascii_lowercase();
            if matches!(
                key.as_str(),
                "access_token" | "token" | "client_secret" | "password" | "api_key" | "apikey"
            ) {
                return true;
            }
        }
    }
    false
}

/// Fixed processing order for the fourteen resource collections.
const KINDS: [(&str, IdentityField); 14] = [
    ("provider_keys", IdentityField::DisplayName),
    ("models", IdentityField::DisplayName),
    ("api_keys", IdentityField::DisplayName),
    ("guardrails", IdentityField::Name),
    ("guardrail_attachments", IdentityField::AttachmentTriple),
    ("mcp_servers", IdentityField::NameOrDisplayName),
    ("a2a_agents", IdentityField::NameOrDisplayName),
    ("cache_policies", IdentityField::Name),
    ("observability_exporters", IdentityField::Name),
    ("rate_limit_policies", IdentityField::Name),
    ("oidc_providers", IdentityField::Name),
    ("claim_mappings", IdentityField::Name),
    ("passthrough_routes", IdentityField::NameOrDisplayName),
    // Singleton: the fixed identity makes a second entry a duplicate
    // at pass 1, enforcing at-most-one row per file.
    (
        "mcp_auth_settings",
        IdentityField::Fixed("mcp_auth_settings"),
    ),
];

/// One id-form model reference a document can carry: the field, the
/// name-form field that replaces it, and how an operator should spell that
/// name form.
///
/// `hint` is not decoration. It is the same as `name_field` for every
/// reference whose name form takes a bare model name, and differs for the
/// one that does not: a cache policy's model scope is written into the
/// free-form `applies_to`, where a bare name parses as no discriminator at
/// all and the policy silently WIDENS to every request instead of failing.
/// An error message that told an operator to "use `applies_to`" would be
/// walking them into that.
pub struct ModelRefIdField {
    pub field: &'static str,
    pub name_field: &'static str,
    pub hint: &'static str,
}

const fn pair(field: &'static str, name_field: &'static str) -> ModelRefIdField {
    ModelRefIdField {
        field,
        name_field,
        hint: name_field,
    }
}

/// The id-form model references a document of `kind` can carry.
///
/// A projected document may point at a Model by resource id instead of by
/// display name, which is what makes a reference survive a rename of the
/// model. The list is public because two consumers must agree on it: the
/// resources file refuses the id form (see [`load_from_str`]) and `aibp
/// export` rewrites it back to the name form, and a field one of them
/// knows about and the other does not is a silent round-trip loss.
pub fn model_ref_id_fields(kind: &str) -> &'static [ModelRefIdField] {
    const API_KEYS: [ModelRefIdField; 1] = [pair("allowed_model_ids", "allowed_models")];
    const MODELS: [ModelRefIdField; 4] = [
        pair("model_id", "model"),
        pair("target_id", "target"),
        pair("embedding_model_id", "embedding_model"),
        pair("default_id", "default"),
    ];
    const CACHE_POLICIES: [ModelRefIdField; 2] = [
        ModelRefIdField {
            field: "applies_to_model_id",
            name_field: "applies_to",
            hint: "applies_to: \"model:<name>\"",
        },
        pair("embedding_model_id", "embedding_model"),
    ];
    const GUARDRAILS: [ModelRefIdField; 1] = [pair("embedding_model_id", "embedding_model")];
    match kind {
        "api_keys" => &API_KEYS,
        "models" => &MODELS,
        "cache_policies" => &CACHE_POLICIES,
        "guardrails" => &GUARDRAILS,
        _ => &[],
    }
}

/// One id-form MCP server reference a document can carry: where it sits,
/// the field, and the name-form field that replaces it.
///
/// The name form spells the server as the `<server>` half of a namespaced
/// `<server>__<tool>` pattern (an ACL side), as a map key (the per-server
/// rate limits), or as a bare entry in a list (the anonymous ceiling);
/// either way the file names the server, and the id form is what a file
/// cannot express.
pub struct McpRefIdField {
    /// Object path from the document root to the object carrying `field`.
    pub path: &'static [&'static str],
    pub field: &'static str,
    pub name_field: &'static str,
}

impl McpRefIdField {
    /// Dotted path an operator sees in the error, e.g. `mcp_access.allow_ids`.
    fn display_path(&self) -> String {
        let mut out = String::new();
        for segment in self.path {
            out.push_str(segment);
            out.push('.');
        }
        out.push_str(self.field);
        out
    }
}

/// The id-form MCP server references a document of `kind` can carry.
///
/// Same contract as [`model_ref_id_fields`], for the other reference that
/// has an id spelling: the resources file refuses it (see [`load_from_str`])
/// and `aibp export` rewrites it back to the name form, and a field one of
/// them knows about and the other does not is a silent round-trip loss.
///
/// `mcp_policies` is deliberately absent — the file source carries no such
/// collection, so there is no document of that kind for a file to reject.
pub fn mcp_ref_id_fields(kind: &str) -> &'static [McpRefIdField] {
    const MCP_AUTH_SETTINGS: [McpRefIdField; 1] = [McpRefIdField {
        path: &["anonymous"],
        field: "server_ids",
        name_field: "servers",
    }];
    const API_KEYS: [McpRefIdField; 3] = [
        McpRefIdField {
            path: &[],
            field: "mcp_rate_limits_by_id",
            name_field: "mcp_rate_limits",
        },
        McpRefIdField {
            path: &["mcp_access"],
            field: "allow_ids",
            name_field: "allow",
        },
        McpRefIdField {
            path: &["mcp_access"],
            field: "deny_ids",
            name_field: "deny",
        },
    ];
    match kind {
        "api_keys" => &API_KEYS,
        "mcp_auth_settings" => &MCP_AUTH_SETTINGS,
        _ => &[],
    }
}

/// The first id-form MCP reference `doc` carries, if any.
fn mcp_ref_id_field(kind: &str, doc: &Value) -> Option<&'static McpRefIdField> {
    mcp_ref_id_fields(kind).iter().find(|f| {
        let mut node = doc;
        for segment in f.path {
            match node.get(segment) {
                Some(next) => node = next,
                None => return false,
            }
        }
        node.get(f.field).is_some()
    })
}

/// Call `f` on every object in `doc` that may carry one of
/// [`model_ref_id_fields`]'s fields, for a document of `kind`.
///
/// Addressed by path rather than by walking the whole document for the
/// field names: `secrets` and `headers` on a guardrail are operator-keyed
/// maps, so a blind walk would treat a secret named `model_id` as a model
/// reference and rewrite it. Extend this when a new nesting site gains a
/// model reference.
pub fn for_each_model_ref_node(
    kind: &str,
    doc: &mut Value,
    f: &mut dyn FnMut(&mut serde_json::Map<String, Value>),
) {
    let Some(root) = doc.as_object_mut() else {
        return;
