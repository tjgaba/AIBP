//! End-to-end tests for the Redis semantic store against a live
//! vector-capable Redis (Redis 8+ / search module).
//!
//! Runs only when `CACHE_TEST_REDIS_VECTOR_URL` is set (CI points it at
//! the same `redis:8-alpine` service the exact-cache tests use). Each
//! test uses unique policy ids so runs never collide with leftovers of
//! earlier ones on a long-lived server.

#![cfg(feature = "redis")]

use std::time::Duration;

use aibp_cache::{RedisSemanticCache, SemanticCacheStore};
use aibp_core::{RedisConnConfig, RedisMode};
use aibp_gateway::{ChatMessage, ChatResponse, FinishReason, UsageStats};

fn vector_url() -> Option<String> {
    std::env::var("CACHE_TEST_REDIS_VECTOR_URL").ok()
}

fn single(url: &str) -> RedisConnConfig {
    RedisConnConfig {
        mode: RedisMode::Single,
        url: Some(url.to_string()),
        ..Default::default()
    }
}

/// Every test gets its own key/index namespace (via the env-namespace
/// hook) so concurrent tests — and concurrent CI runs against one
/// long-lived server — can never see each other's indexes. Without
/// this, the sweep test races sibling tests' just-created (still
/// empty) indexes away.
async fn connect_ns(url: &str, ns: &str) -> RedisSemanticCache {
    let store = RedisSemanticCache::connect(&single(url))
        .await
        .expect("connect")
        .with_env_namespace(ns);
    store.probe().await.expect("vector-capable redis required");
    store
}

fn resp(content: &str) -> ChatResponse {
    ChatResponse {
        logprobs: None,
        more_choices: Vec::new(),
        id: "cmpl-sem-1".into(),
        model: "openai/gpt-4o".into(),
        message: ChatMessage::assistant(content),
        finish_reason: FinishReason::Stop,
        usage: UsageStats::new(3, 5),
        service_tier: None,
    }
}

fn unique(name: &str) -> String {
    format!(
        "{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
}

const TTL: Duration = Duration::from_secs(60);

/// RediSearch indexes a write asynchronously relative to the command
/// reply: an `FT.SEARCH` issued immediately after the `HSET` can miss
/// the just-written document on a loaded runner (issue #922 — a
/// different test failed each CI run, always at a lookup directly
/// after a store). Bounded-retry a lookup the test REQUIRES to hit; a
/// real regression still fails, at the deadline instead of instantly.
/// Miss assertions stay direct — retrying a miss would prove nothing.
async fn lookup_hit(
    store: &RedisSemanticCache,
    policy: &str,
    generation: u32,
    scope_fp: &str,
    embedding: &[f32],
    threshold: f32,
    what: &str,
) -> aibp_cache::SemanticHit {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(hit) = store
            .lookup(policy, generation, scope_fp, embedding, threshold)
            .await
            .expect("lookup")
        {
            return hit;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{what}: no hit within the 2s index-visibility deadline",
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[tokio::test]
async fn nearest_above_threshold_round_trips() {
    let Some(url) = vector_url() else { return };
    let policy = unique("p-roundtrip");
    let store = connect_ns(&url, &policy).await;

    store
        .store(
            &policy,
            0,
            "fp",
            "k1",
            vec![1.0, 0.0, 0.0, 0.0],
            resp("a"),
            TTL,
            100,
        )
        .await
        .unwrap();
    let hit = lookup_hit(
        &store,
        &policy,
        0,
        "fp",
        &[1.0, 0.0, 0.0, 0.0],
        0.9,
        "identical vector must hit",
    )
    .await;
    assert_eq!(hit.response.message.content_str(), "a");
    assert!(hit.similarity > 0.999, "got {}", hit.similarity);
    // Remaining lifetime is reported for the backfill cap.
    let remaining = hit
