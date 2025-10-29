//! [`Resource`] trait and [`ResourceEntry`] wrapper.
//!
//! Every entity stored in etcd (Model, ApiKey, ProviderKey, …) is wrapped in a
//! [`ResourceEntry<T>`] carrying its UUID and the etcd revision it came from.
//!
//! Downstream code (proxy handlers, admin handlers, routing) holds
//! `Arc<ResourceEntry<T>>` and usually wants to reach the `T` directly —
//! hence the `Deref` impl.
//!
//! Spec references: §3 (ResourceEntry<T> Deref to T), §2 (secondary indices
//! keyed by name / api-key value).

use serde::{Deserialize, Serialize};
use std::ops::Deref;

/// Trait every gateway entity implements so the [`crate::snapshot::Snapshot`]
/// can build a secondary name-index without knowing the concrete type.
pub trait Resource: Send + Sync + 'static {
    /// Stable UUID v4 identifying this resource (etcd key suffix).
    ///
    /// **Read the id from the enclosing [`ResourceEntry::id`], not from
    /// here.** Implementations return a `runtime_id` field that the
    /// snapshot loader does not populate, so at runtime this is the empty
    /// string for every entity loaded from etcd — only tests set it. The
    /// trait keeps the method because the snapshot's index construction is
    /// generic over it.
    fn id(&self) -> &str;

    /// Human-readable unique name within the resource kind. Used for
    /// `name → id` lookups and for duplicate-detection on create/update.
    fn name(&self) -> &str;

    /// Prefix segment used for the etcd key (e.g. `"models"`, `"apikeys"`).
    /// Constant per type.
    fn kind() -> &'static str
    where
        Self: Sized;
}

/// Generic wrapper over a typed resource with its etcd coordinates.
///
/// Cheap to clone (fields are small / already Arc'd for nested payloads).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceEntry<T> {
    pub id: String,
    pub value: T,
    pub revision: i64,
}

impl<T> ResourceEntry<T> {
    pub fn new(id: impl Into<String>, value: T, revision: i64) -> Self {
        Self {
            id: id.into(),
            value,
            revision,
        }
    }
}

