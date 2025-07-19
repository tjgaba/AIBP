//! The upstream a usage event's attempt was addressed to, for the OTLP span
//! encoder (`gen_ai.provider.name`, `gen_ai.request.model`,
//! `server.address` / `server.port`).
//!
//! Read off the request's own snapshot at the emission chokepoint rather
//! than threaded through every dispatch path: each event already names the
//! concrete Model row its attempt used (`model_id`) and the ProviderKey it
//! authenticated with, and the snapshot is the one dispatch resolved them
//! from, so the two cannot disagree. Nothing here writes to the request's
//! attribution cell — an event for a failed attempt is emitted after later
//! attempts resolved theirs, and must not move the cell's "last target".

use aibp_core::{AibpSnapshot, ApiSurface, Model, ProviderKey};
use aibp_obs::{genai_provider_name, UpstreamFacts, UsageEvent};

/// The event's upstream, or `None` when it names none the snapshot holds:
/// a pre-dispatch failure on a Model Group, a deleted row, a route with no
/// upstream resource.
pub(crate) fn upstream_facts(
    snap: &AibpSnapshot,
    event: &UsageEvent,
    provider_key_id: &str,
) -> Option<UpstreamFacts> {
    match event.operation.as_str() {
        "mcp" => {
            let server = snap.mcp_servers.get_by_name(&event.mcp_server_name)?;
            return Some(UpstreamFacts::default().with_base_url(&server.value.url));
        }
        "a2a" => {
            // A remote agent has no GenAI provider the gateway can name, but
            // the attribute is required on an `invoke_agent` span as the
            // telemetry-flavour discriminator: the protocol is the flavour.
            let facts = UpstreamFacts {
                provider_name: "a2a".into(),
                ..UpstreamFacts::default()
            };
            return Some(match snap.a2a_agents.get_by_name(&event.a2a_agent_name) {
                Some(agent) => facts.with_base_url(&agent.value.url),
                None => facts,
            });
        }
        "passthrough" => return passthrough_facts(snap, event, provider_key_id),
        _ => {}
    }
    if let Some(row) = snap.models.get_by_id(&event.model_id) {
        let model = &row.value;
        if model.is_routing() || model.is_ensemble() || model.is_semantic() {
            return None;
        }
        let pk = model
            .provider_key_id
            .as_deref()
            .and_then(|id| snap.provider_keys.get_by_id(id));
        let pk = pk.as_ref().map(|e| &e.value);
        let vendor = pk
            .map(|p| p.provider.as_str())
            .filter(|v| !v.is_empty())
            .or(model.provider.as_deref())
            .unwrap_or_default();
        let facts = UpstreamFacts {
            provider_name: genai_provider_name(vendor, pk.and_then(|p| p.adapter)),
            request_model: request_model(model, event).unwrap_or_default(),
            request_model_caller_named: model.display_name.contains('*'),
            ..UpstreamFacts::default()
        };
        return Some(
            match pk.and_then(|p| upstream_base(model, p, &event.operation)) {
                Some(base) => facts.with_base_url(&base),
                None => facts,
            },
        );
    }
    None
}

/// A passthrough route relays to its own `target_url`; the ProviderKey it
