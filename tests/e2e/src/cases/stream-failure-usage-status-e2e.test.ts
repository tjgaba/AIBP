import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startMockSls,
  type MetricSample,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import type { OpenAiUpstreamOptions } from "../harness/upstream-openai.js";

// What the usage record says about a stream that did not end cleanly after
// its `200` headers went out.
//
// An upstream failure after the headers — a dropped connection, an in-band
// error event, a stream that carried nothing — is recorded with the status
// the same failure gets before the headers, and the failure itself as the
// row's error class and message. It used to be recorded as a `200` with no
// error, which the console counts as a success. A caller that walks away
// mid-stream is a `499` on every family, the ensemble judge's stream
// included.
//
// Observed through the SLS exporter, which receives the usage row as the
// control plane does.

const CALLER_PLAINTEXT = "sk-stream-failure-usage-status";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "stream-failure-proj";
const LOGSTORE = "stream-failure-store";

const USAGE = { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 };

function chunk(delta: Record<string, unknown>, finish: string | null = null): string {
  return JSON.stringify({
    id: "chatcmpl-sf",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "relay-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
}

function sseFrame(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

// A stream that sends one piece of content, then loses its connection.
const CUT_AFTER_CONTENT: OpenAiUpstreamOptions = {
  streamEvents: [chunk({ content: "half an ans" }), chunk({ content: "wer" }), chunk({}, "stop"), "[DONE]"],
  disconnectAfterEvents: 1,
  eventDelayMs: 50,
};

// A stream slow enough for the caller to read its first event and leave.
const TRICKLE: OpenAiUpstreamOptions = {
  eventDelayMs: 500,
  streamEvents: [
    chunk({ role: "assistant", content: "one" }),
    chunk({ content: "two" }),
    chunk({ content: "three" }),
    chunk({}, "stop"),
    "[DONE]",
  ],
};

const ANTHROPIC_IN_BAND_ERROR_FRAMES = [
  sseFrame("message_start", {
    type: "message_start",
    message: {
      id: "msg_sf",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  sseFrame("content_block_start", {
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  }),
  sseFrame("content_block_delta", {
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "partial" },
  }),
  sseFrame("error", {
    type: "error",
    error: { type: "rate_limit_error", message: "Number of request tokens has exceeded your rate limit." },
  }),
];

const RESPONSES_FAILED_FRAMES = [
  sseFrame("response.created", {
    type: "response.created",
    sequence_number: 0,
    response: { id: "resp_sf", object: "response", status: "in_progress", model: "gpt-4o", output: [] },
  }),
  sseFrame("response.output_text.delta", {
    type: "response.output_text.delta",
    sequence_number: 1,
    item_id: "msg_sf",
    output_index: 0,
    content_index: 0,
    delta: "partial",
  }),
  sseFrame("response.failed", {
    type: "response.failed",
    sequence_number: 2,
    response: {
      id: "resp_sf",
      object: "response",
      status: "failed",
      model: "gpt-4o",
      output: [],
      error: { code: "server_error", message: "The model failed partway through the response." },
      usage: null,
    },
  }),
];

// The `error` event in the shape that nests its fields under `error` (the
// one OpenAI's own client reads), followed by a `response.failed` with a
// different message. The error event is the stream's first failure, so its
// message is the one the row must carry.
const NESTED_ERROR_MESSAGE = "The deployment hit an internal error while generating.";
const NESTED_ERROR_FRAME = sseFrame("error", {
  type: "error",
  sequence_number: 2,
  error: { type: "server_error", code: null, message: NESTED_ERROR_MESSAGE, param: null },
});
const RESPONSES_NESTED_ERROR_FRAMES = [
  RESPONSES_FAILED_FRAMES[0]!,
  RESPONSES_FAILED_FRAMES[1]!,
  NESTED_ERROR_FRAME,
  sseFrame("response.failed", {
