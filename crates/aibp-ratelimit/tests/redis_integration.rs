//! Shared-counter tests for `RedisStore` against a live Redis.
//!
//! Runs only when `RATELIMIT_TEST_REDIS_URL` is set (CI spins
//! `redis:7-alpine` as a service; absence is a no-op so local unit runs
//! stay hermetic). Two `RedisStore` instances stand in for two DP
//! replicas pointed at one Redis — the exact api7/AIBP-Cloud#798 shape:
//! a limit hit on one replica must already be hit on the other.

use std::sync::Arc;
use std::time::Duration;

use aibp_core::{RateLimit, RateLimitScope, RedisConnConfig, RedisMode};
use aibp_obs::metrics::Metrics;
use aibp_ratelimit::{
    store::redis::DEFAULT_PREFIX, Limiter, MultiReservation, RateStore, RedisStore,
    StreamLeaseRefresh,
};

fn redis_url() -> Option<String> {
    std::env::var("RATELIMIT_TEST_REDIS_URL").ok()
}

fn single(url: &str) -> RedisConnConfig {
    RedisConnConfig {
        mode: RedisMode::Single,
        url: Some(url.to_string()),
        ..Default::default()
    }
}

/// Cluster seed nodes, e.g. `RATELIMIT_TEST_REDIS_CLUSTER_NODES=redis://127.0.0.1:7000,redis://127.0.0.1:7001`.
fn cluster_cfg() -> Option<RedisConnConfig> {
    let nodes = std::env::var("RATELIMIT_TEST_REDIS_CLUSTER_NODES").ok()?;
    Some(RedisConnConfig {
        mode: RedisMode::Cluster,
        nodes: nodes.split(',').map(|s| s.trim().to_string()).collect(),
        ..Default::default()
    })
}

/// Sentinel topology, e.g. `RATELIMIT_TEST_REDIS_SENTINELS=redis://127.0.0.1:26379`
/// plus `RATELIMIT_TEST_REDIS_MASTER=mymaster`.
fn sentinel_cfg() -> Option<RedisConnConfig> {
    let sentinels = std::env::var("RATELIMIT_TEST_REDIS_SENTINELS").ok()?;
    let master = std::env::var("RATELIMIT_TEST_REDIS_MASTER").ok()?;
    Some(RedisConnConfig {
        mode: RedisMode::Sentinel,
        sentinels: sentinels.split(',').map(|s| s.trim().to_string()).collect(),
        master_name: Some(master),
        ..Default::default()
    })
}

/// Unique bucket key per test so they don't clobber each other (the store
/// prefixes with a fixed `aibp:rl`; isolation comes from the key).
fn unique_key(tag: &str) -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!("test:{tag}:{nanos:x}")
}

fn rl() -> RateLimit {
    RateLimit::default()
}

async fn store(url: &str) -> RedisStore {
    RedisStore::connect(&single(url))
        .await
        .expect("redis connect")
}

#[tokio::test]
async fn rpm_counter_is_shared_across_replicas() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await;
    let b = store(&url).await;
    let key = unique_key("rpm");
    let limits = RateLimit {
        rpm: Some(1),
        ..rl()
    };

    // Replica A burns the only slot in the minute window.
    a.acquire(&key, &limits, "a-1")
        .await
        .expect("first allowed");

    // Replica B sees the SAME counter → rejected. Pre-#798 (per-replica
    // memory) this would have been allowed, doubling the limit.
    let err = b
        .acquire(&key, &limits, "b-1")
        .await
        .expect_err("second replica must be rejected by shared counter");
    assert!(
        matches!(
            err,
            aibp_ratelimit::RateLimitError::Requests {
                scope: RateLimitScope::Requests,
                ..
            }
        ),
        "got {err:?}"
    );
}

/// The shared backend must describe a refusal exactly as the local one
/// does: the 429's `x-ratelimit-*` headers are the same contract on a
/// clustered deployment as on a single node.
///
/// The Lua script reports the refused dimension as an INDEX into the
/// same `request_dims` / `token_dims` list the caller pushed into ARGV,
/// so the name is reconstructed on the Rust side. A key carrying several
/// windows is what makes that mapping observable — with a single window
/// any index would decode to the same name.
#[tokio::test]
async fn refusal_detail_survives_the_shared_backend() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await;
    let b = store(&url).await;
    let key = unique_key("detail");
    // rps is looser than rpm here, so the SECOND dimension in the
    // request list is the one that refuses — an off-by-one in the index
    // mapping would report `rps`.
    let limits = RateLimit {
        rps: Some(10),
        rpm: Some(1),
        ..rl()
    };

    a.acquire(&key, &limits, "a-1")
        .await
        .expect("first allowed");
    let err = b
        .acquire(&key, &limits, "b-1")
        .await
        .expect_err("shared counter must refuse the second replica");

    let detail = err.detail();
    assert_eq!(detail.dimension, "rpm", "got {err:?}");
    assert_eq!(detail.limit, 1);
    assert_eq!(detail.remaining, 0);
    assert!(
        (1..=60).contains(&detail.reset_secs),
        "a minute window resets within the minute, got {}",
        detail.reset_secs
    );
}

/// A concurrency refusal from the shared backend carries the gauge's
/// own state plus the fixed hint — the same shape the local store
/// produces, so a client cannot tell the backends apart.
#[tokio::test]
async fn concurrency_refusal_detail_survives_the_shared_backend() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await;
    let b = store(&url).await;
    let key = unique_key("conc-detail");
    let limits = RateLimit {
        concurrency: Some(1),
        ..rl()
    };

    a.acquire(&key, &limits, "a-1")
        .await
        .expect("first allowed");
    let err = b
        .acquire(&key, &limits, "b-1")
        .await
        .expect_err("shared concurrency gauge must refuse");

    let detail = err.detail();
    assert_eq!(detail.dimension, "concurrency", "got {err:?}");
    assert_eq!(detail.limit, 1);
    assert_eq!(detail.remaining, 0);
    assert_eq!(
        detail.reset_secs,
        aibp_ratelimit::CONCURRENCY_RETRY_AFTER_SECS
    );
    assert_eq!(detail.reset_secs, 60);
}

/// Sleep until the next whole second starts.
///
/// The rps counter buckets server-side: the Lua script reads `now` from
/// `redis.call('TIME')` and derives `ws = now - (now % window)`. So the
/// boundary that matters is Redis's clock at script-execution time, and
/// a test that starts at an arbitrary offset into a second is racing
/// whatever is left of it. Aligning first puts a full second between the
/// pair and the next boundary, so only a Redis stalled for more than a
/// second could still split them — which is a real failure, not a race.
///
/// This uses the client clock to align against a server-side bucket,
/// which holds because CI runs Redis as a service container on the same
/// host. A remote Redis with clock skew would need the alignment read
/// from `TIME` instead.
async fn wait_for_second_boundary() {
    use std::time::{SystemTime, UNIX_EPOCH};
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock is after the epoch");
    let remainder = Duration::from_nanos(u64::from(now.subsec_nanos()));
    tokio::time::sleep(Duration::from_secs(1) - remainder).await;
}

#[tokio::test]
async fn rps_window_rolls_over_on_the_shared_counter() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await;
    let b = store(&url).await;
    let key = unique_key("rps");
    let limits = RateLimit {
        rps: Some(1),
        ..rl()
    };

    // The rps counter buckets by whole wall-clock second, so both
    // acquires have to land inside the SAME bucket for the second one to
    // be rejected. Starting mid-second, two Redis round-trips can
    // straddle the boundary and the second call is legitimately allowed
    // — the assertion below then fails with nothing wrong in the code.
    // Wait out whatever is left of the current second first, so the pair
    // begins with a full one ahead of it.
    wait_for_second_boundary().await;

    a.acquire(&key, &limits, "a-1")
        .await
        .expect("first allowed");
    assert!(
        b.acquire(&key, &limits, "b-1").await.is_err(),
        "same second is shared-rejected"
    );

    // Cross the 1s boundary — the next-second key is fresh.
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    b.acquire(&key, &limits, "b-2")
        .await
        .expect("next second has a fresh window");
}

#[tokio::test]
async fn token_usage_is_shared_across_replicas() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await;
    let b = store(&url).await;
    let key = unique_key("tpm");
    let limits = RateLimit {
        tpm: Some(1_000),
        ..rl()
    };

    // A admits then over-commits the minute's token budget.
    a.acquire(&key, &limits, "a-1")
        .await
        .expect("first allowed");
    a.commit(&key, 1_500, "a-1").await;

    // B's pre-check sees tpm > 1000 on the shared counter → rejected.
    let err = b
        .acquire(&key, &limits, "b-1")
        .await
        .expect_err("token cap is shared");
    assert!(
        matches!(err, aibp_ratelimit::RateLimitError::Tokens { .. }),
        "got {err:?}"
    );
}

/// #950: the shared backend must draw the boundary where the local one
/// does. Committed usage landing EXACTLY on the token cap is a spent
/// budget, so the next request — on any replica — is refused. A `>` here
/// would make the observable limit depend on which backend is
/// configured, which is the one thing swapping them must never change.
#[tokio::test]
async fn a_token_window_exactly_on_the_limit_refuses_the_next_request() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await;
    let b = store(&url).await;
    let key = unique_key("tpm-exact");
    let limits = RateLimit {
        tpm: Some(1_000),
        ..rl()
    };

    a.acquire(&key, &limits, "a-1")
        .await
        .expect("first allowed");
    a.commit(&key, 1_000, "a-1").await; // the whole budget, exactly

    let err = b
        .acquire(&key, &limits, "b-1")
        .await
        .expect_err("a fully consumed token budget must stop admitting");
    assert!(
        matches!(err, aibp_ratelimit::RateLimitError::Tokens { .. }),
        "got {err:?}"
    );

    // One token short still admits, so the assertion above is about the
    // budget being spent rather than about any usage at all.
    let under = unique_key("tpm-under");
    a.acquire(&under, &limits, "a-2")
        .await
        .expect("first allowed");
    a.commit(&under, 999, "a-2").await;
    b.acquire(&under, &limits, "b-2")
        .await
        .expect("one token of budget left still admits");
}

#[tokio::test]
async fn concurrency_slot_is_shared_and_released_across_replicas() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await;
    let b = store(&url).await;
    let key = unique_key("conc");
    let limits = RateLimit {
        concurrency: Some(1),
        ..rl()
    };

    // A takes the only in-flight slot.
    a.acquire(&key, &limits, "a-1")
        .await
        .expect("first allowed");
    // B is blocked while A holds it.
    assert!(
        matches!(
            b.acquire(&key, &limits, "b-1").await,
            Err(aibp_ratelimit::RateLimitError::Concurrency { .. })
        ),
        "concurrency slot must be shared across replicas"
    );

    // A finishes → releases the slot (sync + detached ZREM). The ZREM is
    // fire-and-forget, so poll until the slot frees (bounded) rather than
    // assuming a fixed propagation delay that could flake on slow CI.
    a.release(&key, "a-1");
    let mut acquired = false;
    for _ in 0..50 {
        if b.acquire(&key, &limits, "b-2").await.is_ok() {
            acquired = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(acquired, "slot must free up cluster-wide after release");
}

#[tokio::test]
async fn stale_concurrency_slot_is_reclaimed_after_ttl() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    // A 1s slot lifetime plus the one-second rolling-upgrade compatibility
    // margin: a never-released slot (crashed replica) is eventually pruned.
    let a = store(&url).await.with_conc_ttl(1);
    let b = store(&url).await.with_conc_ttl(1);
    let key = unique_key("conc-ttl");
    let limits = RateLimit {
        concurrency: Some(1),
        ..rl()
    };

    a.acquire(&key, &limits, "a-leaked")
        .await
        .expect("first allowed");
    // Never release — simulate a crashed replica holding the slot.
    assert!(
        b.acquire(&key, &limits, "b-1").await.is_err(),
        "slot held while fresh"
    );

    tokio::time::sleep(Duration::from_millis(2_200)).await;
    b.acquire(&key, &limits, "b-2")
        .await
        .expect("stale slot reclaimed after conc_ttl");
}

#[tokio::test]
async fn refreshing_released_member_does_not_recreate_slot() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let a = store(&url).await.with_conc_ttl(1);
    let b = store(&url).await.with_conc_ttl(1);
    let key = unique_key("conc-refresh-release");
    let limits = RateLimit {
        concurrency: Some(1),
        ..rl()
    };

    a.acquire(&key, &limits, "a-stream")
        .await
        .expect("first stream allowed");
    // `commit` removes the member synchronously in Redis and clears the
    // store's ownership record. A queued refresh must neither recreate it
    // nor convert this normal teardown into a terminal stream signal.
    a.commit(&key, 0, "a-stream").await;
    assert_eq!(
        a.refresh_stream_lease_outcome(&key, "a-stream").await,
        StreamLeaseRefresh::Unavailable,
        "a released member is no longer a live shared lease"
    );

    b.acquire(&key, &limits, "b-stream")
        .await
        .expect("refresh after release must not recreate the slot");
}

#[tokio::test]
async fn legacy_integer_member_survives_the_upgrade_prune_boundary() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: RATELIMIT_TEST_REDIS_URL not set");
        return;
    };
    let b = store(&url).await.with_conc_ttl(1);
    let key = unique_key("conc-legacy-upgrade");
    let limits = RateLimit {
        concurrency: Some(1),
        ..rl()
