//! The [`ConfigProvider`] abstraction the supervisor runs against.
//!
//! The real implementation is etcd (see [`crate::etcd_provider`]). Tests
//! plug in an in-memory provider so the supervisor can be exercised
//! deterministically without a container.
//!
//! Decoupling the supervisor from the concrete client also keeps the
//! happy path exercisable through the same trait in tests.

use async_trait::async_trait;
use std::sync::Arc;

/// Raw (key, value, revision) triple as returned by etcd ranges / watches.
/// Values are `serde_json::Value` so callers can run schema validation
/// before typed deserialisation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawEntry {
    pub key: String,
    pub value: Vec<u8>,
    pub revision: i64,
}

/// Events surfaced to the watch consumer. `Resync` is emitted when the
/// supervisor has detected compaction or a reconnect, forcing a full
/// snapshot rebuild rather than delta application.
#[derive(Debug, Clone)]
pub enum WatchEvent {
    Put(RawEntry),
    Delete {
        key: String,
        revision: i64,
    },
    /// Full reload: supervisor has reloaded all entries under the prefix
    /// and is handing the whole set to the consumer in one atomic batch.
    Resync {
        entries: Arc<Vec<RawEntry>>,
        revision: i64,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("etcd connection failed: {0}")]
    Connect(String),
    /// etcd answered and refused the connection — wrong credentials, a
