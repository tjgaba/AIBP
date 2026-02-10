//! Canonical etcd snapshot → resources-file document (the inverse of
//! `aibp_core::filesource`).
//!
//! For each resource kind the exporter re-emits every entry through the
//! same typed model the loader decodes, then rewrites it into idiomatic
//! file form:
//!
//! - **id-stripping** — canonical documents carry no `id` (the typed
//!   models `#[serde(skip)]` their runtime id); the file derives every id
//!   from the entry's name, so nothing to strip beyond what serialization
//!   already omits.
//! - **reference resugaring** — a model's `provider_key_id` becomes
//!   `provider_key: <that key's name>`; a rate-limit policy's `scope_ref`
//!   for `api_key` / `model` scopes becomes the referenced entry's name
//!   (team / member / team_member scopes pass through). A reference that
//!   resolves to no entry in the export set is kept verbatim and a
//!   warning is raised — a dangling reference is a real data issue, not
//!   something to hide.
//! - **api-key identity** — canonical api-key documents have no name, but
//!   the file keys every entry by one; a deterministic `apikey-<hash…>`
//!   display_name is synthesized from the already-safe `key_hash`.
//! - **secret redaction** — see [`super::secrets`].
//!
//! Two entries of one kind that would collapse to the same file identity
//! raise a warning: the file cannot represent both (identities are unique
//! per kind), so surfacing the collision beats silently dropping one.

use std::collections::{BTreeMap, BTreeSet};

use aibp_core::models::GuardrailScopeType;
use aibp_core::AibpSnapshot;
use serde::Serialize;
use serde_json::Value;

use super::secrets::{
    redact_by_key, redact_headers, redact_string_map, redact_top_level, RedactionCtx,
    SecretPlaceholder,
};

/// Guardrail credential field names, at any nesting depth, that are
/// always secrets in the guardrail schema.
const GUARDRAIL_SECRET_KEYS: &[&str] = &[
    "api_key",
    "access_key_secret",
    "secret_access_key",
    "session_token",
];

/// Issues surfaced during a build, split by whether they leave the
/// exported file loadable. `blocking` issues mean the file cannot be
/// loaded back as-is (an identity collision or a dangling reference the
/// loader rejects); the command exits non-zero so a scripted migration
/// can't mistake a broken file for a finished one. `warnings` are
/// everything the operator should see but that still yields a loadable
/// file (a scope-changing guardrail omitted, an inert cache scope, a
/// placeholder-variable collision).
#[derive(Default)]
struct Diagnostics {
    warnings: Vec<String>,
    blocking: Vec<String>,
}

/// The assembled export, ready to emit as YAML plus the side-channel
/// information the command reports on stderr.
pub struct ExportDocument {
    /// `(kind, entries)` in the file's fixed collection order; only
    /// non-empty kinds are included.
    pub collections: Vec<(&'static str, Vec<Value>)>,
    /// Placeholders substituted for live credentials (empty when
    /// `reveal_secrets` is set).
    pub secret_placeholders: Vec<SecretPlaceholder>,
    /// Issues that still yield a loadable file (omitted scope-changing
    /// guardrails, inert cache scopes, placeholder collisions).
    pub warnings: Vec<String>,
    /// Issues that leave the file non-loadable (identity collisions,
    /// dangling references the loader rejects). Non-empty → the command
    /// writes the file for inspection but exits non-zero.
    pub blocking: Vec<String>,
}

/// Build the resources-file document from a decoded etcd snapshot.
pub fn build_export_document(snapshot: &AibpSnapshot, reveal_secrets: bool) -> ExportDocument {
    let mut diag = Diagnostics::default();
    let mut placeholders = Vec::new();

    // Reference resolution maps: etcd id → the name the file keys the
    // entry by. Built once so every resugared reference resolves against
    // the same identities the entries are emitted under.
    let provider_key_names = id_to_name(&snapshot.provider_keys, |pk| pk.display_name.clone());
    let model_names = id_to_name(&snapshot.models, |m| m.display_name.clone());
    let api_key_names = id_to_name(&snapshot.apikeys, |k| synthetic_api_key_name(&k.key_hash));
    let mcp_server_names = id_to_name(&snapshot.mcp_servers, |s| s.name.clone());

    let mut collections: Vec<(&'static str, Vec<Value>)> = Vec::new();

    // provider_keys — identity: display_name; secret: api_key.
    push_kind(
        &mut collections,
        "provider_keys",
        emit_entries(
            &snapshot.provider_keys,
            |pk| pk.display_name.clone(),
            "provider_keys",
            &mut diag,
            |_, _, _| {},
            |doc, identity| {
                let mut ctx = RedactionCtx {
                    kind_token: "PROVIDER_KEY",
                    kind: "provider_keys",
                    identity,
                    reveal: reveal_secrets,
                    out: &mut placeholders,
                };
                redact_top_level(doc, "api_key", &mut ctx);
                // `request.default_headers` are outbound auth headers to the
                // upstream and `request.default_body_fields` can carry a
                // secondary credential — neither is covered by `api_key`, and
                // the OTLP-exporter `headers` map (same shape) is redacted, so
                // these must be too. String values only (a `safe_prompt: true`
                // flag stays intact).
                if let Some(request) = doc.get_mut("request") {
                    redact_string_map(request, "default_headers", "default header", &mut ctx);
                    redact_string_map(
                        request,
                        "default_body_fields",
                        "default body field",
                        &mut ctx,
                    );
                }
            },
        ),
    );

    // models — identity: display_name; resugar provider_key_id → provider_key.
    push_kind(
        &mut collections,
        "models",
        emit_entries(
            &snapshot.models,
            |m| m.display_name.clone(),
            "models",
            &mut diag,
            |doc, identity, diag| {
                resugar_provider_key(doc, identity, &provider_key_names, diag);
                resugar_classifier_provider_key(doc, identity, &provider_key_names, diag);
                resugar_model_refs(doc, "models", "model", identity, &model_names, diag);
                drop_pricing_key(doc, identity, diag);
            },
            |_, _| {},
        ),
    );

    // api_keys — identity: synthesized display_name; key_hash emitted verbatim.
    push_kind(
        &mut collections,
        "api_keys",
        emit_entries(
            &snapshot.apikeys,
            |k| synthetic_api_key_name(&k.key_hash),
            "api_keys",
            &mut diag,
            |doc, identity, diag| {
                if let Value::Object(map) = doc {
                    map.insert("display_name".into(), Value::String(identity.to_string()));
                }
                resugar_allowed_models(doc, identity, &model_names, diag);
                resugar_mcp_refs(doc, identity, &mcp_server_names, diag);
            },
            |_, _| {},
        ),
    );

    // guardrails — identity: name; recursive credential redaction.
    //
    // Every guardrail is exported, attached or not: the file format now
    // carries `guardrail_attachments`, and both sources agree that a
    // guardrail's scope is its attachments and nothing else, so an
    // unattached guardrail is inert on either side (AIBP-Cloud#1450). It
    // used to be the opposite — the file had no attachment collection and a
    // file-defined guardrail applied gateway-wide — so anything not already
    // env-scoped had to be dropped or it would WIDEN on import.
    let mut guardrails = emit_entries(
        &snapshot.guardrails,
        |g| g.name.clone(),
        "guardrails",
        &mut diag,
        |doc, identity, diag| {
            resugar_model_refs(doc, "guardrails", "guardrail", identity, &model_names, diag)
        },
        |doc, identity| {
            let mut ctx = RedactionCtx {
                kind_token: "GUARDRAIL",
                kind: "guardrails",
                identity,
                reveal: reveal_secrets,
                out: &mut placeholders,
            };
            redact_by_key(doc, GUARDRAIL_SECRET_KEYS, &mut ctx);
        },
    );
    guardrails.sort_by(|a, b| {
        a.get("name")
            .and_then(Value::as_str)
            .cmp(&b.get("name").and_then(Value::as_str))
    });
    push_kind(&mut collections, "guardrails", guardrails);

    // guardrail_attachments — the scope that makes each guardrail apply.
    // References are emitted as the file identities the other collections
    // use, since the loader resolves them back to derived ids.
    push_kind(
        &mut collections,
        "guardrail_attachments",
        emit_guardrail_attachments(snapshot, &model_names, &api_key_names, &mut diag),
    );

    // mcp_servers — identity: name; secret: secret.
    push_kind(
        &mut collections,
        "mcp_servers",
        emit_entries(
            &snapshot.mcp_servers,
            |s| s.name.clone(),
            "mcp_servers",
            &mut diag,
            |_, identity, diag| flag_star_in_mcp_server_name(identity, diag),
            |doc, identity| {
                let mut ctx = RedactionCtx {
                    kind_token: "MCP_SERVER",
                    kind: "mcp_servers",
                    identity,
                    reveal: reveal_secrets,
                    out: &mut placeholders,
                };
                redact_top_level(doc, "secret", &mut ctx);
            },
        ),
    );

    // a2a_agents — identity: name; secret: secret.
    push_kind(
        &mut collections,
        "a2a_agents",
        emit_entries(
            &snapshot.a2a_agents,
            |a| a.name.clone(),
            "a2a_agents",
            &mut diag,
            |_, _, _| {},
            |doc, identity| {
                let mut ctx = RedactionCtx {
                    kind_token: "A2A_AGENT",
                    kind: "a2a_agents",
                    identity,
                    reveal: reveal_secrets,
                    out: &mut placeholders,
                };
                redact_top_level(doc, "secret", &mut ctx);
            },
        ),
    );

    // cache_policies — identity: name; no secrets.
    push_kind(
        &mut collections,
        "cache_policies",
        emit_entries(
            &snapshot.cache_policies,
            |c| c.name.clone(),
            "cache_policies",
            &mut diag,
            |doc, identity, diag| {
                resugar_cache_applies_to(doc, identity, &api_key_names, diag);
                resugar_model_refs(
                    doc,
                    "cache_policies",
                    "cache policy",
                    identity,
                    &model_names,
                    diag,
                );
            },
            |_, _| {},
        ),
    );

    // observability_exporters — identity: name; redact OTLP headers.
    push_kind(
        &mut collections,
        "observability_exporters",
        emit_entries(
            &snapshot.observability_exporters,
            |e| e.name.clone(),
            "observability_exporters",
            &mut diag,
            |_, _, _| {},
            |doc, identity| {
                let mut ctx = RedactionCtx {
                    kind_token: "OBSERVABILITY_EXPORTER",
                    kind: "observability_exporters",
                    identity,
                    reveal: reveal_secrets,
                    out: &mut placeholders,
                };
                redact_headers(doc, &mut ctx);
            },
        ),
    );

    // rate_limit_policies — identity: name; resugar scope_ref for
    // api_key / model scopes to the referenced entry's name.
    push_kind(
        &mut collections,
        "rate_limit_policies",
        emit_entries(
            &snapshot.rate_limit_policies,
            |p| p.name.clone(),
            "rate_limit_policies",
            &mut diag,
            |doc, identity, diag| {
                resugar_scope_ref(doc, identity, &model_names, &api_key_names, diag)
            },
            |_, _| {},
        ),
    );

    // oidc_providers — identity: name; secret: hmac_secret. Issuer,
    // audiences and the JWKS endpoint are public trust configuration; a
    // shared-secret provider's `hmac_secret` is the credential every one
    // of its callers authenticates with.
    push_kind(
        &mut collections,
        "oidc_providers",
        emit_entries(
            &snapshot.oidc_providers,
            |p| p.name.clone(),
            "oidc_providers",
            &mut diag,
            |_, _, _| {},
            |doc, identity| {
                let mut ctx = RedactionCtx {
                    kind_token: "OIDC_PROVIDER",
                    kind: "oidc_providers",
                    identity,
                    reveal: reveal_secrets,
                    out: &mut placeholders,
