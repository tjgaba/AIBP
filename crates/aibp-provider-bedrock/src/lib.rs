//! aibp-provider-bedrock — AWS Bedrock runtime provider bridge.
//!
//! Family bridge for [`Adapter::Bedrock`] in the gateway Hub.
//!
//! ## Status (issue #302 Phase G)
//!
//! - [x] D7.1 — AWS SigV4 v4 signature (handled by `aws-sdk-bedrockruntime`)
//! - [x] D7.2.a — Anthropic-on-Bedrock non-streaming dispatch
//!   (`/model/anthropic.claude-*/invoke`, `anthropic_version:
//!   "bedrock-2023-05-31"` in body not header)
//! - [x] D7.6 — Cross-region inference profiles (`us.`/`eu.`/`apac.`/
//!   `global.`/`us-gov.` prefixes stripped by [`bridge::BedrockPublisher::from_model_id`])
//! - [x] D7.2.b — All-publisher streaming via the unified Converse API
//!   (`/model/<id>/converse-stream`). The SDK owns the
//!   `vnd.amazon.eventstream` binary frame decoding; the bridge layer
//!   maps typed events to ChatChunk via `emit_converse_chunk`.
//! - [x] D7.3 — Meta-on-Bedrock dispatch via Converse
//!   (`/model/meta.*/converse`). SDK shapes the Converse JSON body
//!   from typed builders.
//! - [x] D7.4 — Mistral / Amazon Titan / Amazon Nova / Cohere / AI21
//!   dispatch via Converse (same unified path; AWS handles
//!   publisher-specific body shaping inside Bedrock).
//! - [x] Grok and OpenAI GPT 5.6+ addressed through a cross-region
//!   inference profile answer through bedrock-runtime's OpenAI-compatible
//!   Chat Completions endpoint (`/openai/v1/chat/completions`, SigV4), and
//!   fall back to Converse when the request needs a Converse-only feature
//!   (see `openai_compat`).
//!
//! `/v1/messages` and `/v1/messages/count_tokens` for Claude go to
//! `InvokeModel` / `InvokeModelWithResponseStream` / `CountTokens` with the
//! caller's Anthropic body (`native.rs`); everything below is the chat
//! translation the other endpoints use.
//!
//! Anthropic non-streaming keeps the legacy `/invoke` path
//! (`chat_anthropic`) for backward compat with existing operator
//! deployments + e2e test fixtures. Anthropic streaming, and all
//! non-Anthropic dispatch (stream or non-stream), flow through
//! Converse.
//!
//! # Multi-publisher single-entry model
//!
//! AWS Bedrock hosts seven publishers (Anthropic, Meta, Mistral,
//! Amazon Titan, Amazon Nova, Cohere, AI21) under a single Bedrock
//! Runtime API surface. The publisher is encoded in the model id with
//! a `.` separator:
//!
//! - `anthropic.claude-3-5-sonnet-20241022-v2:0`
//! - `meta.llama3-3-70b-instruct-v1:0`
//! - `mistral.mixtral-8x7b-instruct-v0:1`
