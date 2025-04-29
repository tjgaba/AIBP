//! `/v1/messages` and `/v1/messages/count_tokens` for Claude on Vertex
//! AI, served on its own Anthropic Messages routes: `:rawPredict`,
//! `:streamRawPredict` and the `count-tokens:rawPredict` model. The
//! caller's body reaches Claude as it was sent, apart from what
//! [`aibp_provider_anthropic::platform::shape_request`] adapts, and the
//! response — JSON or Anthropic SSE — comes back as Vertex AI sent it.

use std::time::Instant;

use aibp_gateway::media_fetch::{fetch_urls, Encoding};
use aibp_gateway::{BridgeContext, BridgeError, NativeMessages};
use aibp_provider_anthropic::platform::{self, Platform};
use futures::StreamExt;
use http::header::{HeaderName, HeaderValue};
use serde_json::Value;

use super::{
    build_request_headers, map_http_error, outbound_bytes, upstream_model, validate_url_token,
    with_deadline, VertexBridge, VertexPublisher, VertexSecret,
};

pub(super) fn serves_anthropic_messages(upstream_id: &str) -> bool {
    VertexPublisher::from_upstream_id(upstream_id) == Some(VertexPublisher::Anthropic)
}

impl VertexBridge {
    fn anthropic_url(
        &self,
        ctx: &BridgeContext,
        creds: &VertexSecret,
        model: &str,
        action: &'static str,
    ) -> Result<aibp_gateway::url_cache::EndpointUrl, BridgeError> {
        validate_url_token("project", &creds.project)?;
        validate_url_token("region", &creds.region)?;
        validate_url_token("upstream_id", model)?;
        aibp_gateway::url_cache::cached_model_endpoint_url(
            self.url_cache_key(ctx),
            action,
            model,
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &creds.project,
                &creds.region,
            ],
            || {
                let base =
                    self.resolve_api_base(&creds.region, ctx.provider_key.api_base.as_deref())?;
