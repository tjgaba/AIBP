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

// A Claude model without native structured output answers
// `response_format` through a synthetic JSON tool, which cannot stream:
// a streaming request on that route runs non-streaming upstream and the
// result is replayed to the client as a stream. With thinking enabled
// the upstream reply carries a thinking block beside the tool call, and
// the streaming client must receive that reasoning just as the
// non-streaming one does — on every client protocol.

const CALLER = "sk-structured-fake-stream-reasoning";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const REASONING = "The user asked about Ada Lovelace; she was 36.";

const PERSON_SCHEMA = {
  type: "object",
  properties: {
    name: { type: "string" },
    age: { type: "integer" },
  },
};

// Thinking enabled leaves the synthetic tool under the model's own
// `auto`, so the model thinks first and then calls it.
const CLAUDE_REPLY = {
  id: "msg_tool_think",
  type: "message",
  role: "assistant",
  model: "claude-sonnet-4-20250514",
  content: [
    { type: "thinking", thinking: REASONING, signature: "sig-upstream" },
    {
      type: "tool_use",
      id: "toolu_json",
      name: "json_tool_call",
      input: { name: "Ada", age: 36 },
    },
  ],
  stop_reason: "tool_use",
  usage: { input_tokens: 21, output_tokens: 40 },
};

const MODELS = {
  anthropic: "tool-think-anthropic",
  bedrock: "tool-think-bedrock",
  vertex: "tool-think-vertex",
} as const;

interface SseEvent {
  event: string;
  data: Record<string, any>;
}

function parseNamedSse(raw: string): SseEvent[] {
  const events: SseEvent[] = [];
  for (const frame of raw.split("\n\n")) {
    const lines = frame.split("\n");
    const event = lines.find((l) => l.startsWith("event: "))?.slice(7);
    const data = lines.find((l) => l.startsWith("data: "))?.slice(6);
    if (!event || !data) continue;
    events.push({ event, data: JSON.parse(data) });
  }
  return events;
}

function parseChatSse(raw: string): Array<Record<string, any>> {
  return raw
    .split("\n")
    .filter((l) => l.startsWith("data: ") && l !== "data: [DONE]")
    .map((l) => JSON.parse(l.slice(6)));
}

describe("streaming tool-route structured output keeps the reasoning", () => {
  let app: SpawnedApp | undefined;
  let anthropic: OpenAiUpstream | undefined;
  let bedrock: OpenAiUpstream | undefined;
  let vertex: OpenAiUpstream | undefined;
  let etcdReachable = false;

