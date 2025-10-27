//! End-to-end Redis tests against a live Redis instance.
//!
//! Runs only when `CACHE_TEST_REDIS_URL` is set (e.g. on CI which spins
//! `redis:7-alpine` as a service). The unit test module in
//! `src/redis.rs` handles hermetic checks; this file proves the
//! request → upstream → cache round-trip actually round-trips.

#![cfg(feature = "redis")]

use std::time::Duration;

use aibp_cache::{Cache, RedisCache, SemanticCacheStore};
use aibp_core::{RedisConnConfig, RedisMode};
use aibp_gateway::{ChatMessage, ChatResponse, FinishReason, UsageStats};

fn redis_url() -> Option<String> {
    std::env::var("CACHE_TEST_REDIS_URL").ok()
}

fn single(url: &str) -> RedisConnConfig {
    RedisConnConfig {
        mode: RedisMode::Single,
        url: Some(url.to_string()),
        ..Default::default()
    }
}

fn cluster_cfg() -> Option<RedisConnConfig> {
    let nodes = std::env::var("CACHE_TEST_REDIS_CLUSTER_NODES").ok()?;
    Some(RedisConnConfig {
        mode: RedisMode::Cluster,
        nodes: nodes.split(',').map(|s| s.trim().to_string()).collect(),
        ..Default::default()
    })
}

fn sentinel_cfg() -> Option<RedisConnConfig> {
    let sentinels = std::env::var("CACHE_TEST_REDIS_SENTINELS").ok()?;
    let master = std::env::var("CACHE_TEST_REDIS_MASTER").ok()?;
    Some(RedisConnConfig {
        mode: RedisMode::Sentinel,
        sentinels: sentinels.split(',').map(|s| s.trim().to_string()).collect(),
        master_name: Some(master),
        ..Default::default()
    })
}

fn sample(content: &str) -> ChatResponse {
    ChatResponse {
        logprobs: None,
        more_choices: Vec::new(),
        id: "cmpl-int-1".into(),
        model: "openai/gpt-4o".into(),
        message: ChatMessage::assistant(content),
        finish_reason: FinishReason::Stop,
        usage: UsageStats::new(3, 5),
        service_tier: None,
    }
}

#[tokio::test]
async fn put_then_get_round_trips_against_real_redis() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: CACHE_TEST_REDIS_URL not set");
        return;
    };

    let cache = RedisCache::connect(&single(&url))
        .await
        .expect("redis connect")
        .with_prefix(format!("aibp:test:{}", uuid_like()));

    let key = "fp-roundtrip";
    cache.put(key, sample("hello back")).await.unwrap();
    let got = cache.get(key).await.unwrap().expect("hit");
    assert_eq!(got.message.content_str(), "hello back");
    assert_eq!(got.usage.total_tokens, 8);
}

#[tokio::test]
async fn put_then_get_preserves_null_content_through_cache() {
    // #395: a tool_calls response carries `message.content == None`. The
    // cache persists `ChatResponse` as JSON; this proves `None`
    // survives the store→load round-trip as `None` (not coerced to
    // `Some("")`), so a cache hit serves the same `content: null` the
    // upstream returned.
    let Some(url) = redis_url() else {
        eprintln!("skipping: CACHE_TEST_REDIS_URL not set");
        return;
    };

    let cache = RedisCache::connect(&single(&url))
        .await
        .expect("redis connect")
        .with_prefix(format!("aibp:test:{}", uuid_like()));

    let message: ChatMessage =
        serde_json::from_str(r#"{"role":"assistant","content":null}"#).unwrap();
    assert!(message.content.is_none());
    let resp = ChatResponse {
        logprobs: None,
        more_choices: Vec::new(),
        id: "cmpl-null-1".into(),
        model: "openai/gpt-4o".into(),
        message,
        finish_reason: FinishReason::ToolCalls,
        usage: UsageStats::new(3, 5),
        service_tier: None,
    };

    let key = "fp-null-content";
    cache.put(key, resp).await.unwrap();
    let got = cache.get(key).await.unwrap().expect("hit");
    assert!(
        got.message.content.is_none(),
        "null content must round-trip as None, not Some(\"\")"
    );
}

#[tokio::test]
async fn ttl_eviction_drops_entry_after_window() {
    let Some(url) = redis_url() else {
        eprintln!("skipping: CACHE_TEST_REDIS_URL not set");
