//! aibp-cache — response cache for chat completions: an exact-match
//! layer, plus an embedding-similarity (semantic) layer for policies
//! that configure one.
//!
//! The proxy looks up the cache before dispatching to the upstream
//! Bridge. On hit it returns the cached `ChatResponse` directly with an
//! `x-aibp-cache: hit` header; on miss it falls through to the bridge
//! and stores the response with `x-aibp-cache: miss`. When the matched
//! policy carries a `semantic` block, an exact miss additionally probes
//! [`SemanticCacheStore`] with the request's embedding.
//!
//! Backends:
//! - [`MemoryCache`] / [`MemorySemanticCache`] (in-process) — always
//!   available.
//! - `RedisCache` (behind the `redis` feature) — built when the boot
//!   config carries `cache.redis`.
//!
//! The proxy picks the backend per request from the matched
//! `CachePolicy.backend` (see `aibp-proxy::state::CacheBackends`);
//! the boot config only determines which instances exist.
//!
//! Streaming responses aren't cached at this layer — the upstream stream
//! has no terminal value to store.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

mod cache;
mod key;
mod memory;
#[cfg(feature = "redis")]
mod redis;
