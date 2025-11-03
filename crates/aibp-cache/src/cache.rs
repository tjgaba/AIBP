//! [`Cache`] trait — the storage seam every backend implements against.
//!
//! Returning `Result<Option<…>, _>` rather than `Result<…, NotFound>`
//! makes the call site read naturally: cache miss is an expected control
//! flow, not an error.
//!
//! Held behind `Arc<dyn Cache>` in `ProxyState`. Trait objects need
//! `async_trait` until native async-fn-in-traits become dyn-compatible.

use aibp_gateway::ChatResponse;
use async_trait::async_trait;
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    #[error("cache backend error: {0}")]
    Backend(String),
}

/// Outcome of a cache lookup. Public so the proxy can attach the
/// `x-aibp-cache: hit|miss` header without owning string literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOutcome {
    Hit,
    Miss,
}

impl CacheOutcome {
    pub fn as_header_value(self) -> &'static str {
        match self {
            CacheOutcome::Hit => "hit",
            CacheOutcome::Miss => "miss",
        }
    }
}

#[async_trait]
pub trait Cache: Send + Sync + 'static {
    async fn get(&self, key: &str) -> Result<Option<ChatResponse>, CacheError>;
