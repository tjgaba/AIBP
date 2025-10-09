//! End-to-end declarative-write → etcd → admin-read/loader tests.
//!
//! Bracketed by `ADMIN_TEST_ETCD_URL` (mirrors the
//! `CACHE_TEST_REDIS_URL` pattern in `aibp-cache/tests/redis_integration.rs`):
//! tests no-op when unset so local `cargo test` without docker still
//! passes; CI sets the env var via the `etcd` service in
//! `.github/workflows/ci.yml`.
//!
//! Resources reach etcd through direct writes (the declarative path —
//! the same front door the control plane uses); the admin listener and
//! `aibp-etcd::loader` are the read sides. Why a real etcd instead of
//! `InMemoryStore`:
//!
//! 1. Verifies the byte shape operators write (entity-value JSON at
//!    `{prefix}/{kind}/{id}`) against the shape `EtcdConfigStore`
//!    reads — the subkey constants on the two sides have drifted
//!    before, and unit tests against the in-memory store wouldn't
//!    catch it.
//! 2. Catches the `EtcdConfigStore` read impls themselves (the
//!    in-memory store doesn't exercise serde + grpc + revision
//!    plumbing).
//! 3. Exercises the full etcd → ConfigStore → Admin handler read path,
//!    and separately etcd → `aibp-etcd::loader` — the two consumers
//!    of the same key layout.

#![allow(clippy::expect_used)]

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use aibp_admin::{build_router, AdminState, ConfigStore, EtcdConfigStore};
use aibp_core::snapshot::SnapshotHandle;
use aibp_core::{AdminConfig, AibpSnapshot};
use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use etcd_client::{DeleteOptions, Txn, TxnOp};
use serde_json::{json, Value};
use tower::ServiceExt;

const ADMIN_KEY: &str = "admin-it-secret";

fn etcd_url() -> Option<String> {
    std::env::var("ADMIN_TEST_ETCD_URL").ok()
}

/// Per-test prefix so concurrent tests in this binary don't collide.
fn unique_prefix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!(
        "/aibp-admin-it/{nanos:x}-{:?}",
        std::thread::current().id()
    )
    .replace(['(', ')', ' '], "")
}

fn lazy_client_for(url: &str) -> Arc<aibp_etcd::LazyEtcdClient> {
    Arc::new(aibp_etcd::LazyEtcdClient::new(
        vec![url.to_string()],
        None,
        None,
    ))
}

async fn etcd_client_for(url: &str) -> etcd_client::Client {
    etcd_client::Client::connect([url], None)
        .await
        .expect("etcd connect")
}

async fn build_state(url: &str, prefix: &str) -> AdminState {
    let store: Arc<dyn ConfigStore> =
        Arc::new(EtcdConfigStore::new(lazy_client_for(url), prefix, None));
    let handle = SnapshotHandle::new(AibpSnapshot::new());
    let cfg = AdminConfig {
        enabled: true,
        addr: "127.0.0.1:0".into(),
        admin_keys: vec![ADMIN_KEY.into()],
        tls: None,
    };
    AdminState::new(handle, store, &cfg)
}

/// Direct declarative write: entity-value JSON at `{prefix}/{kind}/{id}`.
async fn seed(client: &mut etcd_client::Client, prefix: &str, kind: &str, id: &str, doc: &Value) {
    client
        .put(
            format!("{prefix}/{kind}/{id}"),
            serde_json::to_vec(doc).expect("serialize"),
            None,
        )
        .await
        .expect("direct etcd put");
}

fn auth_get(uri: &str) -> Request<Body> {
    Request::builder()
        .method("GET")
        .uri(uri)
        .header("authorization", format!("Bearer {ADMIN_KEY}"))
        .body(Body::empty())
        .unwrap()
}

fn auth_req(method: &str, uri: &str, body: Option<Value>) -> Request<Body> {
    let body = match body {
        Some(v) => Body::from(v.to_string()),
        None => Body::empty(),
    };
    Request::builder()
        .method(method)
        .uri(uri)
        .header("authorization", format!("Bearer {ADMIN_KEY}"))
        .header("content-type", "application/json")
        .body(body)
        .unwrap()
}

async fn body_json(resp: axum::http::Response<Body>) -> Value {
    let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

/// Seed a document directly, read it back through the Admin HTTP layer
/// (list + get), then delete it directly and assert both reads lose it.
async fn direct_write_read_round_trip(
    url: &str,
    kind: &str,
    list_uri: &str,
    id: &str,
    payload: Value,
) {
    let prefix = unique_prefix();
    let mut client = etcd_client_for(url).await;
    let state = build_state(url, &prefix).await;

    seed(&mut client, &prefix, kind, id, &payload).await;

    // LIST serves the directly-written entry.
    let app = build_router(state.clone());
    let resp = app.oneshot(auth_get(list_uri)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "GET {list_uri}");
    let listed = body_json(resp).await;
    let arr = listed.as_array().expect("list array");
    assert_eq!(arr.len(), 1, "list for {list_uri}: {listed}");
    assert_eq!(arr[0]["id"], id);
    assert!(arr[0]["revision"].as_i64().unwrap_or(0) >= 1);

    // GET by id too.
    let app = build_router(state.clone());
    let item_uri = format!("{list_uri}/{id}");
    let resp = app.oneshot(auth_get(&item_uri)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "GET {item_uri}");
    let got = body_json(resp).await;
    assert_eq!(got["id"], id);
    assert!(
        got["revision"].as_i64().unwrap_or(0) >= 1,
        "GET {item_uri}: {got}"
    );
    // The served value may add defaults, but every written field must come
    // back with the content that was written.
    for (field, written) in payload.as_object().expect("payload object") {
        assert_eq!(
            &got["value"][field], written,
            "GET {item_uri} field {field}: {got}"
        );
    }

    // Direct delete → the read surface empties.
    client
        .delete(format!("{prefix}/{kind}/{id}"), None)
        .await
        .expect("direct etcd delete");
    let app = build_router(state.clone());
    let resp = app.oneshot(auth_get(list_uri)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "GET {list_uri} after delete");
    let listed = body_json(resp).await;
    assert!(listed.as_array().unwrap().is_empty());
