//! What a boot does with a credential the Redis server has an opinion
//! about, against a live `redis:7 --requirepass`.
//!
//! Runs only when `REDIS_AUTH_TEST_URL` + `REDIS_AUTH_TEST_PASSWORD` are
//! set (CI starts a password-protected Redis for it; absence is a no-op
//! so local unit runs stay hermetic).
//!
//! Two properties, and they are the same property seen from both sides:
//! a server that ANSWERS and refuses must be told apart from one that
//! never answered, and a credential supplied through the `password`
//! field must reach the handshake — because the failure that made both
//! of these tests necessary was the gateway reporting `connected` in one
//! case and `redis connect timed out` in the other, never once naming
//! the password.
//!
//! Neither outcome ends a boot. What the classification decides is what
//! the operator is TOLD while the gateway serves degraded, and whether
//! the background re-attach is waiting on a network or on them.

use aibp_core::{RedisConnConfig, RedisMode};
use aibp_redis::{classify_connect_failure, connect_bounded, ConnectFailure, FailurePolicy};

/// `redis://host:port`, with NO credential in it.
fn plain_url() -> Option<String> {
    std::env::var("REDIS_AUTH_TEST_URL").ok()
}

fn password() -> Option<String> {
    std::env::var("REDIS_AUTH_TEST_PASSWORD").ok()
}

fn single(url: &str) -> RedisConnConfig {
    RedisConnConfig {
        mode: RedisMode::Single,
        url: Some(url.to_string()),
        // Short: every refusal case here must return long before this,
        // and a case that does time out should say so quickly.
        timeout_secs: 3,
        ..Default::default()
    }
}

/// `redis://:<password>@host:port` from a plain `redis://host:port`.
fn with_url_credential(url: &str, password: &str) -> String {
    let rest = url.split_once("://").map(|(_, r)| r).unwrap_or(url);
    format!("redis://:{password}@{rest}")
}

/// Connect the way boot does, then prove the connection can actually
/// run a command.
///
/// The round trip is the point, not decoration: a `requirepass` server
/// lets an unauthenticated client open a connection and only refuses the
/// commands, so a connect that returns `Ok` proves nothing at all about
/// the credential. That is exactly how an ignored `password` field
/// produced a boot that logged `connected` and then failed every
/// counter operation for the life of the process.
async fn connect_and_use(cfg: &RedisConnConfig) -> Result<(), redis::RedisError> {
    let policy = FailurePolicy::new(cfg);
    let conn = connect_bounded(cfg, &policy).await?;
    let mut handle = conn.acquire().await?;
    redis::cmd("SET")
        .arg("aibp:auth-connect-test")
        .arg("1")
        .query_async::<()>(&mut handle)
        .await
}

/// The whole finding in one assertion: the server answered, so this is a
/// refusal rather than an outage, and the error must carry what it
/// answered rather than a timeout that never happened.
#[tokio::test]
async fn a_wrong_password_in_the_url_reads_as_a_refusal() {
    let (Some(url), Some(_)) = (plain_url(), password()) else {
        return;
    };
    let cfg = single(&with_url_credential(&url, "definitely-not-the-password"));
    let err = connect_and_use(&cfg)
        .await
        .expect_err("a refused credential must fail the connect");
    assert_eq!(
        classify_connect_failure(&err),
        ConnectFailure::Refused,
        "the server answered; classifying it as an outage is what produced the \
         timeout diagnostic: {err}"
    );
    let text = err.to_string().to_lowercase();
    assert!(
        text.contains("auth"),
        "the error must name the refusal: {err}"
    );
    assert!(
        !text.contains("timed out"),
        "the server answered in milliseconds; calling it a timeout sends the operator \
         looking at the network: {err}"
    );
}

/// The `password` field is the documented way to keep the secret out of
/// the config file. Before this it was parsed and then never applied in
/// `single` mode: the boot logged `connected` and every command failed.
#[tokio::test]
async fn the_password_field_authenticates_when_the_url_carries_no_credential() {
    let (Some(url), Some(pw)) = (plain_url(), password()) else {
        return;
    };
    let cfg = RedisConnConfig {
        password: Some(pw),
        ..single(&url)
    };
    connect_and_use(&cfg)
        .await
        .expect("the configured password must reach the handshake");
}

#[tokio::test]
async fn a_wrong_password_field_reads_as_a_refusal() {
    let (Some(url), Some(_)) = (plain_url(), password()) else {
        return;
    };
    let cfg = RedisConnConfig {
        password: Some("definitely-not-the-password".into()),
        ..single(&url)
    };
    let err = connect_and_use(&cfg)
        .await
        .expect_err("a refused credential must fail the connect");
    assert_eq!(
        classify_connect_failure(&err),
        ConnectFailure::Refused,
        "{err}"
    );
}

/// Precedence, stated in the field's rustdoc and in `config.example.yaml`:
/// the explicit field wins. A stale credential left in the URL must not
/// outrank the one the operator injected through the environment.
#[tokio::test]
async fn the_password_field_overrides_a_credential_in_the_url() {
    let (Some(url), Some(pw)) = (plain_url(), password()) else {
        return;
    };
    let cfg = RedisConnConfig {
