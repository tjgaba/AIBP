import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a monitor-mode output guardrail on a streamed response judges ALL of
// the generated text, on every streamed route. A monitor-only chain never
// holds the stream back, so no hold cap applies to what it scans: a phrase
// that arrives after 256 KiB of output is still a would-be block on the
// request's usage event.
//
// The row is `kind: custom`, which judges the flattened text, so the chat
// route's tool-call arguments reach it through the same text the other
// routes scan.

const CALLER = "sk-monitor-full-output-scan-e2e";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "monitor-full-output-scan-events";
const GUARD_NAME = "monitor-full-output-scan";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const MARKER = "latemonitormarker";
const SCRIPT = `
export function checkOutput(ctx) {
  return ctx.text.includes("${MARKER}") ? { action: "block" } : { action: "none" };
}`;

// 220 × 1250 = 275 000 bytes of clean output ahead of the marker: past the
// 256 KiB (262 144-byte) default hold cap.
const PIECE = "z".repeat(1250);
const pieces = [...Array.from({ length: 220 }, () => PIECE), ` then ${MARKER}`];

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-late",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
const chatDone = [
  JSON.stringify({
    id: "chatcmpl-late",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    usage: { prompt_tokens: 5, completion_tokens: 12, total_tokens: 17 },
  }),
  "[DONE]",
];

const chatContent = [
  chatChunk({ role: "assistant" }),
  ...pieces.map((content) => chatChunk({ content })),
  ...chatDone,
];

const chatToolCall = [
  chatChunk({
    role: "assistant",
    tool_calls: [{ index: 0, id: "call_late", type: "function", function: { name: "lookup", arguments: "" } }],
  }),
  ...pieces.map((args) => chatChunk({ tool_calls: [{ index: 0, function: { arguments: args } }] })),
  ...chatDone,
];

const responsesText = [
  JSON.stringify({ type: "response.created", response: { id: "resp_late" } }),
  ...pieces.map((delta) => JSON.stringify({ type: "response.output_text.delta", delta })),
  JSON.stringify({
    type: "response.completed",
    response: { id: "resp_late", status: "completed", usage: { input_tokens: 5, output_tokens: 12 } },
  }),
  "[DONE]",
];

const anthropicText = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_late",
