//! Sentinel failover / reconnect coverage for [`aibp_redis::RedisConn`].
//!
//! Runs only when `REDIS_FAILOVER_SENTINELS` and `REDIS_FAILOVER_MASTER`
//! are set, pointing at a master + replica + sentinel topology (CI brings
//! one up). The test forces a Sentinel failover, then proves that after
//! [`RedisConn::note_error`] the next [`RedisConn::acquire`] re-resolves
//! the *new* master — a write (rejected by a read-only replica) succeeds
//! only if the connection followed the promotion.

use std::time::Duration;

use aibp_core::{RedisConnConfig, RedisMode};
use aibp_redis::{connect, RedisConn};
use redis::AsyncCommands;

fn sentinel_cfg() -> Option<(RedisConnConfig, String, String)> {
    let sentinels = std::env::var("REDIS_FAILOVER_SENTINELS").ok()?;
    let master = std::env::var("REDIS_FAILOVER_MASTER").ok()?;
    let first_sentinel = sentinels.split(',').next().unwrap().trim().to_string();
    let cfg = RedisConnConfig {
        mode: RedisMode::Sentinel,
        sentinels: sentinels.split(',').map(|s| s.trim().to_string()).collect(),
        master_name: Some(master.clone()),
        // Optional: when the master is password-protected this exercises
        // the ACL auth path to the Sentinel-discovered master too.
        username: std::env::var("REDIS_FAILOVER_USERNAME").ok(),
        password: std::env::var("REDIS_FAILOVER_PASSWORD").ok(),
        ..Default::default()
    };
    Some((cfg, first_sentinel, master))
}

async fn master_addr(sentinel_url: &str, master: &str) -> (String, String) {
    let client = redis::Client::open(sentinel_url).expect("sentinel client");
    let mut conn = client
        .get_multiplexed_async_connection()
        .await
        .expect("sentinel conn");
    let addr: Vec<String> = redis::cmd("SENTINEL")
        .arg("get-master-addr-by-name")
        .arg(master)
        .query_async(&mut conn)
        .await
        .expect("get-master-addr");
    (addr[0].clone(), addr[1].clone())
}

/// One Sentinel round trip. The polling below opens a connection per call
/// and treats an error as "ask again", so a Sentinel that is briefly
/// unreachable mid-failover does not end the test.
async fn sentinel_query<T: redis::FromRedisValue>(
    sentinel_url: &str,
    cmd: &redis::Cmd,
) -> redis::RedisResult<T> {
    let mut conn = redis::Client::open(sentinel_url)?
        .get_multiplexed_async_connection()
        .await?;
    cmd.query_async(&mut conn).await
}

/// Whether the sentinel is in TILT mode. A sentinel that finds its own
/// timer ran more than two seconds late — a runner that descheduled it
/// under load — stops acting for thirty seconds, failovers included, so
/// a failover it accepted does not start until TILT ends.
async fn sentinel_tilted(sentinel_url: &str) -> bool {
    sentinel_query::<String>(sentinel_url, redis::cmd("INFO").arg("sentinel"))
        .await
        .is_ok_and(|info| info.lines().any(|l| l.trim() == "sentinel_tilt:1"))
}

/// Sentinel's own view of the failover, for the message of a test that
/// gave up on it.
async fn sentinel_state(sentinel_url: &str, master: &str) -> String {
    let info = sentinel_query::<String>(sentinel_url, redis::cmd("INFO").arg("sentinel"))
        .await
        .unwrap_or_else(|e| format!("INFO sentinel failed: {e}"));
    let fields = sentinel_query::<Vec<String>>(
        sentinel_url,
        redis::cmd("SENTINEL").arg("MASTER").arg(master),
    )
    .await
