//! aibp-core — primitives shared across every other aibp crate.
//!
//! Four responsibilities:
//! 1. **Config** ([`config::Config`]) — bootstrap YAML/TOML/JSON loader.
//! 2. **Resources** ([`resource::Resource`], [`resource::ResourceEntry`]) — trait
//!    and wrapper for every entity stored in etcd.
//! 3. **Snapshot** ([`snapshot::ResourceTable`], [`snapshot::SnapshotHandle`]) —
//!    lock-free read path via `ArcSwap`, O(1) lookup by id or name.
//! 4. **Errors** ([`error::ProxyError`], [`error::AdminError`],
//!    [`error::BootstrapError`]) — the three error envelopes that show up at
//!    the two HTTP surfaces plus startup.
//!
//! This crate is intentionally framework-agnostic — no axum, no reqwest.
//! `IntoResponse` impls live in `aibp-proxy` / `aibp-admin`.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

pub mod config;
pub mod config_status;
pub mod error;
pub mod filesource;
pub mod forwarded_headers;
pub mod header_template;
pub mod host;
pub mod mcp_openapi;
pub mod models;
pub mod resource;
pub mod sched;
pub mod similarity;
pub mod snapshot;
pub mod version;
pub mod wildcard;

pub use config::{
    AdminConfig, AutoDumpConfig, CacheBackend, CacheConfig, ClientTypeRule, Config,
    DebugListenerConfig, EtcdConfig, EtcdTlsConfig, HeapProfilingConfig, HistogramBucketsConfig,
    ManagedConfig, ObservabilityConfig, ProxyConfig, ProxyListener, RateLimitBackend,
    RateLimitConfig, RealIpConfig, RedisConnConfig, RedisMode, RequestIdConfig, TlsConfig,
    UrlRewriteRule, CREDENTIAL_HEADERS,
};
pub use config_status::{
    hash_bytes, hash_entries, AppliedSnapshot, ConfigMetricsView, ConfigRejectionSnapshot,
    ConfigState, ConfigStatus, ConfigStatusView, IncomingRejection, LazyHash, LoadObservation,
