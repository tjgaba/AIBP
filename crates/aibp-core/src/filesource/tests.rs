//! Pipeline tests for the resources-file source. Everything goes
//! through [`load_from_str`] with a closed env map — no process-global
//! environment mutation, no filesystem.

use super::*;
use std::collections::HashMap;

fn env_of(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn load(contents: &str, env: &HashMap<String, String>) -> Result<AibpSnapshot, FileSourceErrors> {
    load_from_str(contents, "resources.yaml", 1, &|name| {
        env.get(name).cloned()
    })
}

fn errors_of(result: Result<AibpSnapshot, FileSourceErrors>) -> Vec<String> {
    result
        .expect_err("expected load errors")
        .errors
        .iter()
        .map(ToString::to_string)
        .collect()
}

const FULL_VALID_FILE: &str = r#"
_format_version: "1"

provider_keys:
  - display_name: openai-prod
    provider: openai
    api_key: ${OPENAI_API_KEY}
    api_base: https://${UPSTREAM_HOST}/v1

models:
  - display_name: gpt-4o
    provider: openai
    model_name: gpt-4o-2024-11-20
    provider_key: openai-prod
  - display_name: gpt-4o-mini
    provider: openai
    model_name: gpt-4o-mini
    provider_key: openai-prod
  - display_name: balanced
    routing:
      strategy: round_robin
      targets:
        - model: gpt-4o
        - model: gpt-4o-mini

api_keys:
  - display_name: ci-bot
    key_env: E2E_CI_BOT_KEY
    allowed_models: ["gpt-4o", "balanced"]
    jwt_subject: agent-ci-bot
    jwt_provider: corp-keycloak
  - display_name: ops
    key_hash: 91ed2dbc407561556f3e7be98ba0bd2a57986d6a868c482d867d19c6d40d201c
    allowed_models: ["*"]

guardrails:
  - name: no-secrets
    kind: keyword
    patterns:
      - kind: literal
        value: topsecret

guardrail_attachments:
  - guardrail_id: no-secrets
    scope_type: env
    priority: 100

mcp_servers:
  - name: github
    url: https://mcp.example.com/mcp

a2a_agents:
  - name: helper
    url: https://a2a.example.com/agent

cache_policies:
  - name: default-cache
    enabled: true
    ttl_seconds: 600

observability_exporters:
  - name: otel
    kind: otlp_http
    endpoint: https://otel.example.com/v1/traces

rate_limit_policies:
  - name: cap-gpt4o
    scope: model
    scope_ref: gpt-4o
    window: minute
    max_requests: 300
  - name: cap-ci-bot
    scope: api_key
    scope_ref: ci-bot
    window: minute
    max_requests: 60
  - name: cap-team
    scope: team
    scope_ref: team-uuid-1
    window: hour
    max_requests: 1000
  - name: premium-family
    conditions:
      - dimension: team
        operator: in
        value: ["team-uuid-1"]
      - logic: or
        children:
          - dimension: model
            operator: in
            value: ["gpt-4o"]
          - dimension: provider
            operator: "=="
            value: anthropic
    group_by: [member]
    limits:
      rpm: 20

oidc_providers:
  - name: corp-keycloak
    issuer: https://sso.example.com/realms/agents
    audiences: ["aibp-gateway"]
    required_scopes: ["ai.access"]

claim_mappings:
  - name: finance-dept
    jwt_provider: corp-keycloak
    priority: 100
    match:
      - claim: department
        op: exact
        values: ["finance"]
      - claim: groups
        op: contains
        values: ["ai-users"]
    resolve:
      api_key: ops
"#;

fn full_env() -> HashMap<String, String> {
    env_of(&[
        ("OPENAI_API_KEY", "sk-upstream"),
        ("UPSTREAM_HOST", "api.openai.com"),
        ("E2E_CI_BOT_KEY", "sk-ci-plaintext"),
    ])
}

#[test]
fn full_valid_file_loads_every_kind() {
    let snap = load(FULL_VALID_FILE, &full_env()).expect("full file must load");
    assert_eq!(snap.provider_keys.len(), 1);
    assert_eq!(snap.models.len(), 3);
    assert_eq!(snap.apikeys.len(), 2);
    assert_eq!(snap.guardrails.len(), 1);
    assert_eq!(snap.guardrail_attachments.len(), 1);
    assert_eq!(snap.mcp_servers.len(), 1);
    assert_eq!(snap.a2a_agents.len(), 1);
    assert_eq!(snap.cache_policies.len(), 1);
    assert_eq!(snap.observability_exporters.len(), 1);
    assert_eq!(snap.rate_limit_policies.len(), 4);
    assert_eq!(snap.oidc_providers.len(), 1);
    assert_eq!(snap.claim_mappings.len(), 1);

    // The OIDC provider loads with serde defaults filled.
    let idp = snap.oidc_providers.get_by_name("corp-keycloak").unwrap();
    assert_eq!(
        idp.value.issuer.as_deref(),
        Some("https://sso.example.com/realms/agents")
    );
    assert_eq!(idp.value.identity_claim, "sub");
    assert!(idp.value.enabled);

    // The ci-bot key carries its JWT identity binding.
    let ci_bot_hash = crate::models::ApiKey::hash_bearer("sk-ci-plaintext");
    let ci_bot = snap.apikeys.get_by_name(&ci_bot_hash).unwrap();
    assert_eq!(ci_bot.value.jwt_subject.as_deref(), Some("agent-ci-bot"));
    assert_eq!(ci_bot.value.jwt_provider.as_deref(), Some("corp-keycloak"));

    // The claim mapping loads and its `resolve.api_key` name sugar
    // resolved to the ops key's derived id.
    let cm = snap.claim_mappings.get_by_name("finance-dept").unwrap();
    assert_eq!(cm.value.jwt_provider, "corp-keycloak");
    assert_eq!(cm.value.priority, 100);
    assert_eq!(cm.value.match_.len(), 2);
    assert_eq!(cm.value.resolve.api_key_id, derive_id("api_keys", "ops"));

    // Interpolation landed in the provider key (full + partial).
    let pk = snap.provider_keys.get_by_name("openai-prod").unwrap();
    assert_eq!(pk.value.api_key, "sk-upstream");
    assert_eq!(
        pk.value.api_base.as_deref(),
        Some("https://api.openai.com/v1")
    );

    // The model's provider_key name sugar resolved to the derived id.
    let model = snap.models.get_by_name("gpt-4o").unwrap();
    assert_eq!(
        model.value.provider_key_id.as_deref(),
        Some(derive_id("provider_keys", "openai-prod").as_str()),
    );
    assert_eq!(model.id, derive_id("models", "gpt-4o"));

    // key_env became the SHA-256 of the plaintext; the api_keys name
    // index is keyed by key_hash (matching the etcd path).
    let expected_hash = crate::models::ApiKey::hash_bearer("sk-ci-plaintext");
    let key = snap
        .apikeys
        .get_by_name(&expected_hash)
        .expect("hashed key");
    assert_eq!(key.id, derive_id("api_keys", "ci-bot"));

    // scope_ref resolution per scope: model / api_key → derived ids,
    // team → verbatim.
    let by_policy_name = |n: &str| {
        snap.rate_limit_policies
            .entries()
            .into_iter()
            .find(|e| e.value.name == n)
            .unwrap()
    };
    assert_eq!(
        by_policy_name("cap-gpt4o").value.scope_ref,
        Some(derive_id("models", "gpt-4o")),
    );
    assert_eq!(
        by_policy_name("cap-ci-bot").value.scope_ref,
        Some(derive_id("api_keys", "ci-bot")),
    );
    assert_eq!(
        by_policy_name("cap-team").value.scope_ref.as_deref(),
        Some("team-uuid-1")
    );

    // The conditional form loads with the same name sugar one level
    // down: a `model` leaf's values resolve to derived ids; `team` and
    // string-dimension values pass through verbatim (AIBP-Cloud#892).
    let premium = by_policy_name("premium-family");
    assert!(premium.value.is_conditional());
    let conditions = serde_json::to_value(premium.value.conditions.as_ref().unwrap()).unwrap();
    assert_eq!(conditions[0]["value"][0], "team-uuid-1");
    assert_eq!(
        conditions[1]["children"][0]["value"][0],
        derive_id("models", "gpt-4o")
    );
    assert_eq!(conditions[1]["children"][1]["value"], "anthropic");
}

#[test]
fn conditional_policy_with_unknown_model_name_is_a_load_error() {
    // Same contract as scope_ref: a typo in a conditions model
    // reference must fail the load, never become a silently-dead leaf.
    let file = r#"
_format_version: "1"

provider_keys:
  - display_name: pk
    provider: openai
    api_key: sk-x
models:
  - display_name: gpt-4o
    provider: openai
    model_name: gpt-4o
    provider_key: pk
rate_limit_policies:
  - name: bad-ref
    conditions:
      - dimension: model
        operator: in
        value: ["no-such-model"]
    limits:
      rpm: 5
"#;
    let errors = errors_of(load(file, &env_of(&[])));
    // Exactly one error: the dangling reference itself, so the test
    // proves the unknown-model leaf alone fails the load.
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("no-such-model"), "{errors:?}");
}

#[test]
fn dead_knob_on_a_group_is_a_declarative_load_error() {
    // The strict write path (declarative resources file) rejects a knob
    // the kind never resolves — a silently-dead `cost` on a Model Group
    // was the #962 class. Stored etcd rows load leniently instead (the
    // loader strips + reports); a file the operator edits fails fast
    // with the field named.
    let file = r#"
_format_version: "1"

provider_keys:
  - display_name: pk
    provider: openai
    api_key: sk-x
models:
  - display_name: gpt-4o
    provider: openai
    model_name: gpt-4o
    provider_key: pk
  - display_name: balanced
    routing:
      targets:
        - model: gpt-4o
    cost:
      input_per_1k: 0.5
      output_per_1k: 1.5
"#;
    let errors = errors_of(load(file, &env_of(&[])));
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("balanced"), "{errors:?}");
}

#[test]
fn ids_are_deterministic_across_two_loads() {
    let env = full_env();
    let a = load(FULL_VALID_FILE, &env).unwrap();
    let b = load(FULL_VALID_FILE, &env).unwrap();
    for name in ["gpt-4o", "gpt-4o-mini", "balanced"] {
        assert_eq!(
            a.models.get_by_name(name).unwrap().id,
            b.models.get_by_name(name).unwrap().id,
            "model {name} id must be stable across reloads",
        );
    }
    assert_eq!(
        a.provider_keys.get_by_name("openai-prod").unwrap().id,
        b.provider_keys.get_by_name("openai-prod").unwrap().id,
    );
}

#[test]
fn missing_format_version_is_a_load_error() {
    let errs = errors_of(load("models: []\n", &env_of(&[])));
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(
        errs[0].contains("missing mandatory _format_version"),
        "{errs:?}"
    );
}

#[test]
fn unrecognized_format_version_is_a_load_error() {
    let errs = errors_of(load("_format_version: \"2\"\n", &env_of(&[])));
    assert!(errs[0].contains("unrecognized _format_version"), "{errs:?}");
    // An unquoted `1` parses as a YAML integer — the error nudges toward
    // quoting instead of claiming the version is missing.
    let errs = errors_of(load("_format_version: 1\n", &env_of(&[])));
    assert!(errs[0].contains("quote it"), "{errs:?}");
}

#[test]
fn unknown_top_level_key_is_a_load_error() {
    let errs = errors_of(load("_format_version: \"1\"\nmodles: []\n", &env_of(&[])));
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(
        errs[0].contains("unknown top-level key `modles`"),
        "{errs:?}"
    );
    assert!(
        errs[0].contains("provider_keys"),
        "should list the collections: {errs:?}"
    );
}

#[test]
fn empty_and_multi_document_files_are_load_errors() {
    let errs = errors_of(load("", &env_of(&[])));
    assert!(errs[0].contains("file is empty"), "{errs:?}");

    let errs = errors_of(load(
        "_format_version: \"1\"\n---\n_format_version: \"1\"\n",
        &env_of(&[]),
    ));
    assert!(errs[0].contains("single YAML document"), "{errs:?}");
}

#[test]
fn interpolation_error_names_kind_entry_and_field_path() {
    let contents = r#"
_format_version: "1"
provider_keys:
  - display_name: pk
    api_key: ${MISSING_KEY}
"#;
    let errs = errors_of(load(contents, &env_of(&[])));
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].starts_with("provider_keys[0]"), "{errs:?}");
    assert!(errs[0].contains("field `api_key`"), "{errs:?}");
    assert!(errs[0].contains("`MISSING_KEY`"), "{errs:?}");
}

#[test]
fn duplicate_identity_within_a_kind_is_a_load_error() {
    let contents = r#"
_format_version: "1"
provider_keys:
  - display_name: dup
    api_key: sk-1
  - display_name: dup
    api_key: sk-2
"#;
    let errs = errors_of(load(contents, &env_of(&[])));
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(
        errs[0].contains("duplicate provider_keys entry"),
        "{errs:?}"
    );
    assert!(
        errs[0].contains("provider_keys[0]"),
