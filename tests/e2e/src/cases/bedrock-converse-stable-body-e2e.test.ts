import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the same chat request, sent repeatedly to a Bedrock model answered
// through Converse, reaches Bedrock as the same bytes every time. Bedrock
// prompt caching matches the prompt prefix exactly, with `tools` first, so a
// body that differs between identical requests is never read from cache.
//
// The request carries a tool with several parameters and a replayed tool call
// with several arguments: the two places a JSON object travels inside the
// Converse body. Every client endpoint that can reach Converse is driven, and
// `/v1/messages` to Claude, which Bedrock answers through InvokeModel, is held
// to the same standard.

const CALLER_PLAINTEXT = "sk-bedrock-converse-stable-body";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const REPEATS = 5;

const CONVERSE_REPLY = {
  output: { message: { role: "assistant", content: [{ text: "Found it." }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 20, outputTokens: 3, totalTokens: 23 },
  metrics: { latencyMs: 5 },
};
const CONVERSE_STREAM = eventStream([
  ["messageStart", { role: "assistant" }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "Found it." } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["messageStop", { stopReason: "end_turn" }],
  ["metadata", { usage: { inputTokens: 20, outputTokens: 3, totalTokens: 23 }, metrics: { latencyMs: 5 } }],
]);

const INVOKE_REPLY = {
  id: "msg_stable_body",
  type: "message",
  role: "assistant",
  model: "claude-haiku-4-5-20251001",
  content: [{ type: "text", text: "Found it." }],
  stop_reason: "end_turn",
  usage: { input_tokens: 20, output_tokens: 3 },
};

const SYSTEM = "You are a coding assistant.";
const QUESTION = "Find TODO in src.";
const TOOL_OUTPUT = "src/main.rs:3: // TODO";
const PARAMETERS = {
  type: "object",
  properties: {
    pattern: { type: "string" },
    path: { type: "string" },
    include: { type: "string" },
    context: { type: "integer" },
    ignore_case: { type: "boolean" },
    max_results: { type: "integer" },
  },
