//! The [`Hub`] dispatches `ChatFormat` requests to the matching
//! [`Bridge`] based on the target [`ProviderKey`]'s vendor identity and
//! wire-shape adapter. There is no per-`Provider`-enum lookup — vendor
//! identity is an open string (`ProviderKey.provider`) and routing
//! falls through a closed 5-value `Adapter` family enum.
//!
//! Hubs are constructed once at startup (spec §1 step 7 — before the
//! proxy router is built) and hold:
//!
//! - `specialized_bridges` — keyed on `ProviderKey.provider` (vendor
//!   string, e.g. `"deepseek"`, `"cohere"`). Used when a specific
//!   vendor needs handling that diverges from its wire-shape default
//!   (e.g. DeepSeek's `reasoning_content` lift, Cohere's chat-compat
//!   namespace).
//! - `family_bridges` — keyed on [`Adapter`] (wire shape: `openai`,
//!   `anthropic`, `bedrock`, `vertex`, `azure-openai`). The default
//!   bridge for any vendor whose `ProviderKey.adapter` matches that
//!   wire shape and has no specialized override.
//!
//! [`Hub::dispatch_two_tier`] looks up specialized first, then falls
//! back to the family bridge. A new catalog vendor admitted by cp-api
//! works without a DP code change: the family bridge for its adapter
//! handles the request using `ProviderKey.api_base` for the upstream.
//!
//! Closes the dispatch half of api7/AIBP-Cloud#302 Phase A and the
//! routing half of api7/AIBP-Cloud#417.

use aibp_core::models::{Adapter, ProviderKey};
use dashmap::DashMap;
use std::sync::Arc;

use crate::bridge::Bridge;

/// The `upstream_protocol` metric label for a request that never
/// selected an upstream, or one whose ProviderKey resolves to no bridge
/// at all (AIBP-Cloud#1403).
///
/// Deliberately the SAME spelling the other unresolved metric
/// dimensions use (`provider`, `provider_key_id`, …): a second sentinel
/// would split every query that filters the unresolved traffic out.
pub const UPSTREAM_PROTOCOL_UNKNOWN: &str = "unknown";

/// The upstream API protocol a request dispatched through `pk` speaks,
/// as the bounded `upstream_protocol` metric label value
/// (AIBP-Cloud#1403).
///
/// Mirrors [`Hub::dispatch_two_tier`] exactly, and must keep doing so:
/// a ProviderKey whose `provider` has a specialized bridge never
/// reaches the adapter tier, so reading `pk.adapter` alone would report
/// `unknown` for the canonical `provider: "openai"` key that cp-api
/// writes without one. `upstream_protocol_label_matches_dispatched_bridge`
/// in aibp-server pins the agreement against the real registrations.
///
/// A free function rather than a [`Hub`] method because it is called
/// from the metric emit path, which resolves the ProviderKey row once
/// per request (`usage_attr::ResolvedPk`) and has no Hub in hand.
pub fn upstream_protocol(pk: &ProviderKey) -> &'static str {
    match pk.provider.as_str() {
        // The two vendors `build_hub()` registers a specialized bridge
        // for. Both speak their own name on the wire.
        "openai" => Adapter::Openai.wire_protocol(),
        "anthropic" => Adapter::Anthropic.wire_protocol(),
        _ => pk
            .adapter
            .map(Adapter::wire_protocol)
            .unwrap_or(UPSTREAM_PROTOCOL_UNKNOWN),
    }
}

/// Registry of vendor strings + adapter families → bridges.
///
/// `DashMap` lets us register bridges after construction (useful for tests
/// and for future dynamic-reload scenarios) without taking out a lock on
/// the lookup path.
#[derive(Default)]
pub struct Hub {
    /// Wire-shape default bridges. Keyed on [`Adapter`] — the closed
    /// 5-value protocol family enum. Every catalog vendor whose
    /// `ProviderKey.adapter` matches one of these resolves here if
    /// no specialized override is registered.
    family_bridges: DashMap<Adapter, Arc<dyn Bridge>>,
    /// Vendor-specific override bridges. Keyed on
    /// `ProviderKey.provider` (vendor string). Used when a specific
    /// vendor needs handling that diverges from its wire-shape default.
    specialized_bridges: DashMap<String, Arc<dyn Bridge>>,
}

impl Hub {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register the family-tier (wire-shape default) bridge for an
    /// [`Adapter`]. Overwrites any previous entry for the same adapter,
    /// matching live-reconfigure semantics.
    pub fn register_family(&self, adapter: Adapter, bridge: Arc<dyn Bridge>) {
        self.family_bridges.insert(adapter, bridge);
    }

    /// Register a specialized (vendor-specific) bridge keyed on the
    /// `ProviderKey.provider` vendor string. Overwrites any previous
    /// entry for the same vendor key.
    pub fn register_specialized(&self, provider: impl Into<String>, bridge: Arc<dyn Bridge>) {
        self.specialized_bridges.insert(provider.into(), bridge);
    }

    /// Look up a specialized vendor bridge by its `ProviderKey.provider`
    /// vendor string. Used by handlers (chat preflight, background
    /// model checks) that need to confirm a vendor has a registered
    /// bridge without committing to a full dispatch. Returns `None`
    /// when no specialized override is registered — callers should
    /// then fall through to `family_bridge_for` for the catalog
    /// default path.
    pub fn get_specialized(&self, provider: &str) -> Option<Arc<dyn Bridge>> {
        self.specialized_bridges.get(provider).map(|r| r.clone())
    }

