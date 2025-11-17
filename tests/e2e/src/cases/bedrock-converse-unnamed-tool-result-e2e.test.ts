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

// E2E: a `role:"tool"` message with no `tool_call_id`, sent to a Bedrock
// model answered through Converse, reaches Bedrock as a `toolResult` under a
// generated `toolUseId` rather than being dropped from the conversation;
// Bedrock decides what to make of it.
//
// Converse serves every streamed Bedrock request and every non-streamed
// request to a non-Anthropic publisher.

const CALLER_PLAINTEXT = "sk-bedrock-unnamed-tool-result";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CONVERSE_REPLY = {
  output: { message: { role: "assistant", content: [{ text: "It is sunny." }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 20, outputTokens: 4, totalTokens: 24 },
  metrics: { latencyMs: 5 },
};
const CONVERSE_STREAM = eventStream([
  ["messageStart", { role: "assistant" }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "It is sunny." } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["messageStop", { stopReason: "end_turn" }],
  ["metadata", { usage: { inputTokens: 20, outputTokens: 4, totalTokens: 24 }, metrics: { latencyMs: 5 } }],
]);

const MESSAGES = [
  { role: "user", content: "Weather in Paris?" },
  {
    role: "assistant",
    content: null,
    tool_calls: [
      { id: "tooluse_1", type: "function", function: { name: "get_weather", arguments: "{}" } },
    ],
  },
  { role: "tool", content: "sunny" },
];
const TOOLS = [
  {
    type: "function",
    function: { name: "get_weather", parameters: { type: "object", properties: {} } },
  },
];

describe("Bedrock Converse: a tool result without tool_call_id", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const received: Array<{ path: string; body: any }> = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
