//! `/v1/messages` and `/v1/messages/count_tokens` for Claude on Bedrock,
//! served on Bedrock's own Anthropic Messages routes: `InvokeModel`,
//! `InvokeModelWithResponseStream` and `CountTokens`. The caller's body
//! reaches Claude as it was sent, apart from what
//! [`aibp_provider_anthropic::platform::shape_request`] adapts, and the
//! response comes back in the same wire.

use std::sync::OnceLock;
use std::time::Instant;

use aibp_gateway::media_fetch::{fetch_urls, Encoding};
use aibp_gateway::{BridgeContext, BridgeError, NativeMessages};
use aibp_provider_anthropic::platform::{self, Platform};
use aws_sdk_bedrockruntime::error::SdkError;
use aws_sdk_bedrockruntime::primitives::Blob;
use aws_sdk_bedrockruntime::types::error::ResponseStreamError;
use aws_sdk_bedrockruntime::types::{CountTokensInput, InvokeModelTokensRequest, ResponseStream};
use serde_json::Value;

use crate::bridge::{
    strip_region_prefix, upstream_model, validate_model_id_chars, BedrockBridge, BedrockPublisher,
    BedrockSecret,
};

/// Whether `/v1/messages` for `upstream_id` takes Bedrock's own Anthropic
/// route: an `anthropic.` model id, region prefix or not, and an ARN that
/// names a Claude model. An ARN that hides its model (an application
/// inference profile) keeps the chat translation.
pub(crate) fn serves_anthropic_messages(upstream_id: &str) -> bool {
    if upstream_id.starts_with("arn:") {
        return upstream_id.contains("claude");
    }
    BedrockPublisher::from_model_id(upstream_id) == Some(BedrockPublisher::Anthropic)
}

impl BedrockBridge {
    pub(crate) async fn native_messages(
        &self,
        mut body: Value,
        ctx: &BridgeContext,
    ) -> Result<NativeMessages, BridgeError> {
        let upstream_id = upstream_model(ctx)?;
        validate_model_id_chars(upstream_id)?;
        let stream = body.get("stream").and_then(Value::as_bool) == Some(true);
        let fetched = fetch_urls(platform::media_urls(&body), ctx, Encoding::Base64).await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        platform::inline_media(&mut body, Platform::Bedrock, &fetched)
            .map_err(BridgeError::InvalidRequest)?;
        drop(fetched);
        let mut betas = platform::header_betas(ctx.client_headers.as_deref());
        betas.extend(crate::bridge::header_betas(ctx));
        platform::shape_request(&mut body, Platform::Bedrock, upstream_id, betas);
        let bytes = Vec::from(
            aibp_gateway::json_body(&body)
                .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?,
        );
        drop(body);

        let client = self.build_client_from_ctx(ctx).await?;
        let started = Instant::now();
        let deadline = ctx.deadline;
        if !stream {
            let resp = client
                .invoke_model()
                .model_id(upstream_id)
                .content_type("application/json")
                .accept("application/json")
                .body(Blob::new(bytes))
                .send()
                .await
                .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;
            let json: Value = serde_json::from_slice(resp.body().as_ref())
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
            return Ok(NativeMessages::Json(json));
        }

        let mut resp = client
            .invoke_model_with_response_stream()
            .model_id(upstream_id)
            .content_type("application/json")
            .accept("application/json")
            .body(Blob::new(bytes))
            .send()
            .await
            .map_err(|e| crate::errors::sdk_error(e, started, deadline))?;

        // The first event is awaited here, before the response is committed,
        // so an exception Bedrock raises before any content (a throttle is
        // the common one) fails this attempt and the caller can fail over.
        let first = match deadline {
            Some(d) => tokio::time::timeout(d.saturating_sub(started.elapsed()), resp.body.recv())
                .await
                .map_err(|_| BridgeError::Timeout {
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    cause: String::new(),
                })?,
            None => resp.body.recv().await,
        };
        let first = match first {
            Ok(Some(event)) => event_bytes(event),
            Ok(None) => return Err(BridgeError::StreamAborted),
            Err(e) => return Err(stream_error(&e).into_bridge_error()),
        };
        let frames = async_stream::stream! {
            if let Some(frame) = first {
                yield Ok(frame);
            }
            loop {
                match resp.body.recv().await {
                    Ok(Some(event)) => {
                        if let Some(frame) = event_bytes(event) {
                            yield Ok(frame);
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let err = stream_error(&e);
                        yield Ok(platform::error_frame(err.kind, &err.message));
                        break;
