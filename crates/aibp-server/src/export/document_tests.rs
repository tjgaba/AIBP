use super::*;
use aibp_core::resource::ResourceEntry;
use serde_json::json;

fn provider_key(display_name: &str, api_key: &str) -> aibp_core::models::ProviderKey {
    serde_json::from_value(json!({"display_name": display_name, "api_key": api_key})).unwrap()
}

fn model_value(json: Value) -> aibp_core::models::Model {
    serde_json::from_value(json).unwrap()
}

fn find<'a>(doc: &'a ExportDocument, kind: &str) -> &'a [Value] {
    doc.collections
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, v)| v.as_slice())
        .unwrap_or(&[])
}

#[test]
fn provider_key_ref_resugars_to_name() {
    let snap = AibpSnapshot::new();
    snap.provider_keys.insert(ResourceEntry::new(
        "pk-uuid-1",
        provider_key("openai-prod", "sk-live"),
        1,
    ));
    snap.models.insert(ResourceEntry::new(
        "m-uuid-1",
        model_value(json!({
            "display_name": "gpt-4o",
            "provider": "openai",
            "model_name": "gpt-4o-2024-11-20",
            "provider_key_id": "pk-uuid-1"
        })),
        1,
    ));

    let doc = build_export_document(&snap, false);
    let models = find(&doc, "models");
    assert_eq!(models.len(), 1);
    // Canonical id reference gone; file name sugar in its place.
    assert!(models[0].get("provider_key_id").is_none());
    assert_eq!(models[0]["provider_key"], json!("openai-prod"));
}

/// A classifier's key reference resugars to a name, like a model's.
#[test]
fn classifier_provider_key_ref_resugars_to_name() {
    let snap = AibpSnapshot::new();
    snap.provider_keys.insert(ResourceEntry::new(
        "pk-uuid-ts",
        provider_key("typesafe-prod", "ts-live"),
        1,
    ));
    let router = |pk: &str| {
        model_value(json!({
            "display_name": "jev-router",
            "semantic": {
                "classifier": {"type": "jev", "provider_key_id": pk},
                "routes": [{"name": "code", "target": "m", "description": "code"}],
                "default": "m"
            }
        }))
    };
    snap.models
        .insert(ResourceEntry::new("m-uuid-r", router("pk-uuid-ts"), 1));
    let doc = build_export_document(&snap, false);
    let classifier = &find(&doc, "models")[0]["semantic"]["classifier"];
    assert!(classifier.get("provider_key_id").is_none());
    assert_eq!(classifier["provider_key"], json!("typesafe-prod"));
    assert!(doc.blocking.is_empty(), "{:?}", doc.blocking);

    let snap = AibpSnapshot::new();
    snap.models
        .insert(ResourceEntry::new("m-uuid-r", router("pk-gone"), 1));
    let doc = build_export_document(&snap, false);
    assert_eq!(
        find(&doc, "models")[0]["semantic"]["classifier"]["provider_key_id"],
        json!("pk-gone")
    );
    assert!(
        doc.blocking
            .iter()
            .any(|w| w.contains("jev-router") && w.contains("pk-gone")),
        "{:?}",
        doc.blocking
    );
}

#[test]
fn dangling_provider_key_ref_is_kept_and_warned() {
    let snap = AibpSnapshot::new();
    snap.models.insert(ResourceEntry::new(
        "m-uuid-1",
        model_value(json!({
            "display_name": "orphan",
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": "pk-does-not-exist"
        })),
        1,
    ));
    let doc = build_export_document(&snap, false);
    let models = find(&doc, "models");
    assert_eq!(models[0]["provider_key_id"], json!("pk-does-not-exist"));
    assert!(models[0].get("provider_key").is_none());
    // A dangling provider_key_id makes the file non-loadable → blocking.
    assert!(
        doc.blocking
            .iter()
            .any(|w| w.contains("dangling") && w.contains("orphan")),
        "{:?}",
        doc.blocking
    );
}

#[test]
fn api_key_gets_synthetic_name_and_keeps_key_hash() {
    let snap = AibpSnapshot::new();
    let key_hash = "91ed2dbc407561556f3e7be98ba0bd2a57986d6a868c482d867d19c6d40d201c";
    snap.apikeys.insert(ResourceEntry::new(
        "k-uuid-1",
        serde_json::from_value(json!({"key_hash": key_hash, "allowed_models": ["*"]})).unwrap(),
        1,
    ));
    let doc = build_export_document(&snap, false);
    let keys = find(&doc, "api_keys");
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0]["display_name"], json!("apikey-91ed2dbc40756155"));
    // key_hash is already hashed — emitted verbatim, no placeholder.
    assert_eq!(keys[0]["key_hash"], json!(key_hash));
    assert!(doc.secret_placeholders.is_empty());
}

#[test]
fn scope_ref_resolves_for_model_and_api_key_scopes() {
    let snap = AibpSnapshot::new();
    let key_hash = "aa".repeat(32);
    snap.models.insert(ResourceEntry::new(
            "m-uuid-1",
            model_value(json!({"display_name": "gpt-4o", "provider": "openai", "model_name": "x", "provider_key_id": "pk"})),
            1,
        ));
    snap.apikeys.insert(ResourceEntry::new(
        "k-uuid-1",
        serde_json::from_value(json!({"key_hash": key_hash, "allowed_models": ["*"]})).unwrap(),
        1,
    ));
    snap.provider_keys
        .insert(ResourceEntry::new("pk", provider_key("pk", "sk"), 1));
    for (name, scope, scope_ref) in [
        ("cap-model", "model", "m-uuid-1"),
        ("cap-key", "api_key", "k-uuid-1"),
        ("cap-team", "team", "team-uuid-9"),
    ] {
        snap.rate_limit_policies.insert(ResourceEntry::new(
            format!("rlp-{name}"),
            serde_json::from_value(json!({
                "name": name, "scope": scope, "scope_ref": scope_ref,
                "window": "minute", "max_requests": 10
            }))
            .unwrap(),
            1,
        ));
    }

    let doc = build_export_document(&snap, false);
    let policies = find(&doc, "rate_limit_policies");
    let by_name = |n: &str| policies.iter().find(|p| p["name"] == json!(n)).unwrap();
    assert_eq!(by_name("cap-model")["scope_ref"], json!("gpt-4o"));
    assert_eq!(
        by_name("cap-key")["scope_ref"],
        json!(synthetic_api_key_name(&"aa".repeat(32)))
    );
    // team scope passes through verbatim.
    assert_eq!(by_name("cap-team")["scope_ref"], json!("team-uuid-9"));
}

#[test]
fn duplicate_identity_within_a_kind_warns() {
    let snap = AibpSnapshot::new();
    // Two provider keys with the same display_name but distinct ids —
    // possible in raw etcd, impossible in the file.
    snap.provider_keys
        .insert(ResourceEntry::new("pk-a", provider_key("dup", "sk-a"), 1));
    snap.provider_keys
        .insert(ResourceEntry::new("pk-b", provider_key("dup", "sk-b"), 1));
    let doc = build_export_document(&snap, false);
    // Duplicate identity makes the file non-loadable → blocking.
    assert!(
        doc.blocking
            .iter()
            .any(|w| w.contains("share the identity") && w.contains("dup")),
        "{:?}",
        doc.blocking
    );
}

#[test]
fn provider_key_request_default_headers_and_body_fields_are_redacted() {
    let snap = AibpSnapshot::new();
    let pk: aibp_core::models::ProviderKey = serde_json::from_value(json!({
        "display_name": "pk",
        "api_key": "sk-main-SECRET",
        "request": {
            "default_headers": { "x-tenant-token": "hdr-SECRET" },
            "default_body_fields": { "api_key": "body-SECRET", "safe_prompt": true }
        }
    }))
    .unwrap();
    snap.provider_keys.insert(ResourceEntry::new("pk-1", pk, 1));
    let doc = build_export_document(&snap, false);
    let rendered = serde_json::to_string(&find(&doc, "provider_keys")).unwrap();
    for secret in ["sk-main-SECRET", "hdr-SECRET", "body-SECRET"] {
        assert!(!rendered.contains(secret), "leaked {secret}: {rendered}");
    }
    // Non-string body field preserved.
    let pk_out = &find(&doc, "provider_keys")[0];
    assert_eq!(
        pk_out["request"]["default_body_fields"]["safe_prompt"],
        json!(true)
    );
}

#[test]
fn cache_policy_api_key_applies_to_resugars_to_derived_id() {
    use aibp_core::filesource::derive_id;
    let snap = AibpSnapshot::new();
    let key_hash = "cd".repeat(32);
    snap.apikeys.insert(ResourceEntry::new(
        "k-uuid-1",
        serde_json::from_value(json!({"key_hash": key_hash, "allowed_models": ["*"]})).unwrap(),
        1,
    ));
    snap.cache_policies.insert(ResourceEntry::new(
        "cp-1",
        serde_json::from_value(json!({"name": "cap-key", "applies_to": "api_key:k-uuid-1"}))
            .unwrap(),
        1,
    ));
    snap.cache_policies.insert(ResourceEntry::new(
        "cp-2",
        serde_json::from_value(json!({"name": "cap-model", "applies_to": "model:gpt-4o"})).unwrap(),
        1,
    ));
    let doc = build_export_document(&snap, false);
    let policies = find(&doc, "cache_policies");
    let by_name = |n: &str| policies.iter().find(|p| p["name"] == json!(n)).unwrap();
    // api_key id → the id the file loader will derive from the api key's
    // synthesized name, so the policy still matches after reload.
    let expected = format!(
        "api_key:{}",
        derive_id("api_keys", &synthetic_api_key_name(&"cd".repeat(32)))
    );
    assert_eq!(by_name("cap-key")["applies_to"], json!(expected));
    // model scope matches by alias — unchanged.
    assert_eq!(by_name("cap-model")["applies_to"], json!("model:gpt-4o"));
}

#[test]
fn cache_policy_dangling_api_key_applies_to_is_kept_and_warned() {
    let snap = AibpSnapshot::new();
    snap.cache_policies.insert(ResourceEntry::new(
        "cp-1",
        serde_json::from_value(json!({"name": "orphan", "applies_to": "api_key:missing-uuid"}))
            .unwrap(),
        1,
    ));
    let doc = build_export_document(&snap, false);
    assert_eq!(
        find(&doc, "cache_policies")[0]["applies_to"],
        json!("api_key:missing-uuid")
    );
    assert!(
        doc.warnings
            .iter()
            .any(|w| w.contains("dangling") && w.contains("orphan")),
        "{:?}",
        doc.warnings
    );
}

#[test]
fn placeholder_env_var_collision_across_identities_warns() {
    let snap = AibpSnapshot::new();
    // Two provider keys whose display_names differ only in a character
    // `sanitize` folds to `_` → the same derived env var.
    snap.provider_keys.insert(ResourceEntry::new(
        "pk-a",
        provider_key("openai-prod", "sk-a"),
        1,
    ));
    snap.provider_keys.insert(ResourceEntry::new(
        "pk-b",
        provider_key("openai.prod", "sk-b"),
        1,
    ));
    let doc = build_export_document(&snap, false);
    assert!(
        doc.warnings
            .iter()
            .any(|w| w.contains("same environment variable")),
        "{:?}",
        doc.warnings
    );
}

#[test]
fn default_export_emits_no_live_provider_secret() {
    let snap = AibpSnapshot::new();
    snap.provider_keys.insert(ResourceEntry::new(
        "pk-1",
        provider_key("openai-prod", "sk-super-secret-do-not-leak"),
        1,
    ));
    let doc = build_export_document(&snap, false);
    let pks = find(&doc, "provider_keys");
    assert_eq!(
        pks[0]["api_key"],
        json!("${AIBPSECRET_PROVIDER_KEY_OPENAI_PROD_API_KEY}")
    );
    // Secret must appear nowhere in the assembled collections.
    let rendered =
        serde_json::to_string(&doc.collections.iter().map(|(_, v)| v).collect::<Vec<_>>()).unwrap();
    assert!(
        !rendered.contains("sk-super-secret-do-not-leak"),
        "{rendered}"
