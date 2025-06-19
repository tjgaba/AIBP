import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: Anthropic /v1/messages STREAMING usage telemetry (#245,
// dp-blocker). Parity with the OpenAI streaming fix (#225).
//
// Pre-fix the Anthropic passthrough streaming branch forwarded the
// upstream SSE bytes verbatim WITHOUT parsing them, so the DP recorded
// prompt_tokens=0 / completion_tokens=0 for every streaming
// /v1/messages request — silently zeroing budget enforcement and
// under-counting billed tokens across the whole Anthropic-SDK
// streaming surface.
//
// This test drives a real streaming /v1/messages request through the
// DP binary against a mock Anthropic streaming upstream whose SSE
// carries non-zero token counts (input_tokens in message_start,
// output_tokens in message_delta), then scrapes the DP's own
// /metrics endpoint and asserts the per-request LLM token counters
// are NON-ZERO. With the pre-#245 bug these counters stay at 0, so
// this test fails red on a regression.
//
// Why metrics rather than cp-api: the DP e2e harness runs the gateway
// standalone (no cp-api in the loop). `aibp_llm_input_tokens_total` /
// `aibp_llm_output_tokens_total` are recorded by the same
// emit_anthropic_usage_event call that ships the UsageEvent, so a
// non-zero token counter proves the streaming usage parser ran.
//
// References:
// - Issue: api7/AIBP-Cloud#245
// - Anthropic streaming wire shape:
//   https://docs.anthropic.com/en/api/messages-streaming

const CALLER_PLAINTEXT = "sk-anth-stream-usage-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Anthropic streaming SSE frames. The harness wraps each as
// `data: <frame>\n\n`; the DP parser keys off the JSON `type` field
// (it does not require the textual `event:` line). input_tokens lands
// in message_start; the running output_tokens lands in message_delta.
const INPUT_TOKENS = 37;
const OUTPUT_TOKENS = 52;
const STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_e2e_245",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: INPUT_TOKENS, output_tokens: 1 },
    },
  }),
  JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "hello there" },
  }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({
