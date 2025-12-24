//! Connecting to an etcd that really has authentication enabled.
//!
//! Bracketed by `ETCD_AUTH_TEST_URL` (the pattern
//! `crates/aibp-admin/tests/etcd_integration.rs` uses for
//! `ADMIN_TEST_ETCD_URL`): the tests no-op when it is unset so a local
//! `cargo test` without docker still passes. CI starts the cluster and
//! sets the variables in `.github/workflows/ci.yml`.
//!
//! Two things need a server that answers rather than a stub. The wording
//! and status code etcd really returns for a wrong password is what the
//! whole "refused, not unreachable" split rests on; and the recovery
//! path — an etcd that was unreachable at connect time coming back, being
//! authenticated on the retry, and the gateway applying a configuration
//! from it — is only meaningful end to end.

#![allow(clippy::expect_used)]

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aibp_etcd::{EtcdConfigProvider, ProviderError, Supervisor};
use etcd_client::ConnectOptions;

fn auth_etcd() -> Option<(String, String, String)> {
    let url = std::env::var("ETCD_AUTH_TEST_URL").ok()?;
    let user = std::env::var("ETCD_AUTH_TEST_USER").ok()?;
    let password = std::env::var("ETCD_AUTH_TEST_PASSWORD").ok()?;
    Some((url, user, password))
}

fn unique_prefix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!("/aibp-auth-it-{nanos}")
}

fn host_port(url: &str) -> String {
    url.trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
        .to_string()
}

/// Accept on `listen` and pipe both directions to `target`, from the
/// moment this is called — so a test can leave the endpoint dead first
/// and bring it up afterwards.
async fn start_forwarder(listen: std::net::SocketAddr, target: String) {
    let listener = tokio::net::TcpListener::bind(listen)
        .await
        .expect("relay bind");
    tokio::spawn(async move {
        while let Ok((mut client, _)) = listener.accept().await {
            let target = target.clone();
            tokio::spawn(async move {
                let Ok(mut upstream) = tokio::net::TcpStream::connect(&target).await else {
                    return;
                };
