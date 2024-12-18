//! Ensemble config attached to a [`Model`](super::Model).
//!
//! When a Model carries an `ensemble` block, the proxy fans the request
//! out to every panel member concurrently, then calls the judge model to
//! synthesize a single answer from the panel responses. Unlike a
//! [`Routing`](super::Routing) model — which picks ONE target per request
//! — an ensemble model calls ALL panel members and combines their output.
//!
//! Panel members and the judge reference other (direct) Models by
//! `display_name`, the same way routing targets do. Mutual exclusivity
//! with the direct-upstream fields and `routing` is enforced by the
//! runtime schema (`super::schema`), not by this type.

use serde::{Deserialize, Serialize};

/// One member of an ensemble panel. The member model is named either by
/// `model` (its display name) or by `model_id` (its resource id); a member
/// must carry at least one of the two.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema, PartialEq)]
pub struct PanelMember {
    /// Model alias for a direct model that receives one panel request.
    /// Read only when `model_id` is absent.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    #[schemars(length(min = 1))]
    pub model: String,
    /// Resource id of the direct model that receives one panel request.
    /// Present, it is authoritative and `model` is ignored: the id is
    /// resolved against the models in the current configuration, so
    /// renaming that model keeps this member pointing at it with no edit
    /// to this document. An id resolving to no model is a panel member
    /// that does not exist, exactly as a `model` naming no model is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub model_id: Option<String>,
    /// Sampling temperature for this panel member. Omit it to keep the request's temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0))]
    pub temperature: Option<f32>,
    /// Sampling seed for this panel member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Reserved for a future voting/quorum strategy. AIBP currently ignores
    /// this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<u32>,
}

impl PanelMember {
    /// The display name of the model this member points at, resolved
    /// against the current configuration: `model_id` when it is set,
    /// `model` otherwise.
    pub fn model_ref<'a>(&'a self, snapshot: &super::AibpSnapshot) -> std::borrow::Cow<'a, str> {
        super::resolve_model_ref(snapshot, &self.model, self.model_id.as_deref())
    }

    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            model_id: None,
            temperature: None,
            seed: None,
            weight: None,
        }
    }
}

