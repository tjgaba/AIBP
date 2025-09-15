import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  sumMetric,
  waitConfigPropagation,
  type MetricSample,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `aibp_request_e2e_latency_seconds` carries `side`. `downstream` is
// the request as the caller experienced it — the observation this metric
// has always recorded — and `upstream` is how long the upstream took on the
// attempt that produced the response. The two observations of one request
// carry the same labels apart from `side`, and a request that never reached
// an upstream (a cache hit) has no upstream side at all.

const KEY = "sk-e2e-latency-side";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const E2E = "aibp_request_e2e_latency_seconds";

/** How long every upstream below takes before it answers. */
const UPSTREAM_DELAY_MS = 300;
const U = UPSTREAM_DELAY_MS / 1000;

const CHAT_COMPLETION = {
  id: "chatcmpl-side",
  object: "chat.completion",
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};
const CHAT_EVENTS = [
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}',
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}',
  "[DONE]",
];
const ANTHROPIC_MESSAGE = {
  id: "msg_side",
  type: "message",
  role: "assistant",
  model: "claude-3-5-haiku-20241022",
  content: [{ type: "text", text: "hi" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 3, output_tokens: 1 },
};
const MESSAGES_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: { ...ANTHROPIC_MESSAGE, content: [], stop_reason: null, usage: { input_tokens: 3, output_tokens: 0 } },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hi" } }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } }),
  JSON.stringify({ type: "message_stop" }),
];
const RESPONSE = {
  id: "resp-side",
  object: "response",
  status: "completed",
  model: "gpt-4o-mini",
  output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "hi" }] }],
  usage: { input_tokens: 3, output_tokens: 1, total_tokens: 4 },
};
const RESPONSES_EVENTS = [
  JSON.stringify({ type: "response.created", response: { ...RESPONSE, status: "in_progress", output: [] } }),
  JSON.stringify({ type: "response.output_text.delta", delta: "hi" }),
  JSON.stringify({ type: "response.completed", response: RESPONSE }),
  "[DONE]",
