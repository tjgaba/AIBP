import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Structured outputs on Anthropic-protocol upstreams. A chat caller (or a
// `/v1/responses` caller, whose `text.format` the bridge turns into
// `response_format`) that asks for JSON used to get prose: the field was
// consumed and dropped. It now becomes one of two request shapes, picked
// by the target model's family:
//
//   * Claude 4.5 and later → `output_config.format`, the model's own
//     structured-output control.
//   * everything else (older Claude, and non-Claude models behind
//     Anthropic-compatible endpoints) → a synthetic `json_tool_call` tool
//     under a forced `tool_choice`, whose call the decoder translates back
//     into plain JSON content.

const CALLER_PLAINTEXT = "sk-anthropic-structured-output";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PERSON_SCHEMA = {
  type: "object",
  properties: {
    name: { type: "string" },
    age: { type: "integer" },
  },
};

const RESPONSE_FORMAT = {
  type: "json_schema",
  json_schema: { name: "person", schema: PERSON_SCHEMA, strict: true },
};

// What a Claude 4.5+ model returns once `output_config.format` constrains
// it: ordinary text that happens to be the JSON document.
const NATIVE_REPLY = {
  id: "msg_native_json",
  type: "message",
  role: "assistant",
  model: "claude-sonnet-4-5-20250929",
  content: [{ type: "text", text: '{"name":"Ada","age":36}' }],
  stop_reason: "end_turn",
  usage: { input_tokens: 14, output_tokens: 9 },
};

// What the tool path gets back: the model calls the synthetic tool, and
// the call's input is the answer.
const TOOL_REPLY = {
  id: "msg_tool_json",
  type: "message",
  role: "assistant",
  model: "claude-3-5-haiku-20241022",
  content: [
    {
      type: "tool_use",
      id: "toolu_json",
      name: "json_tool_call",
      input: { name: "Ada", age: 36 },
    },
  ],
  stop_reason: "tool_use",
  usage: { input_tokens: 21, output_tokens: 12 },
};

function lastBody(upstream: OpenAiUpstream): Record<string, unknown> {
  const last = upstream.receivedRequests.at(-1);
  expect(last?.path).toBe("/v1/messages");
  return JSON.parse(last!.body);
}

function chat(app: SpawnedApp, body: unknown): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

describe("chat response_format → Anthropic structured outputs", () => {
  let app: SpawnedApp | undefined;
  let nativeUpstream: OpenAiUpstream | undefined;
  let toolUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
