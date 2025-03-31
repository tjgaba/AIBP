import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: OpenAI client → OpenAI upstream — `tool_calls` round-trip on
// both the non-streaming and streaming paths.
//
// Pins the two-issue contract pair the gateway-internal wire types
// previously dropped (api7/ai-gateway#220 + #202):
//
//   1. Non-streaming: when the upstream returns
//      `choices[].message.tool_calls`, the caller MUST observe the
//      same array on its response (id, function.name,
//      function.arguments preserved verbatim) and
//      `choices[].finish_reason === "tool_calls"`.
//   2. Streaming: when the upstream emits SSE chunks where
//      `choices[].delta.tool_calls[i].function.arguments` arrives
//      across multiple chunks (the standard OpenAI fragmenting
//      convention), the caller MUST be able to concatenate the
//      arguments fragments into the original JSON without loss.
//
// Reference contracts:
// - OpenAI tools spec:
//   <https://platform.openai.com/docs/api-reference/chat/create#chat-create-tools>
// - OpenAI streaming choices[].delta.tool_calls shape:
//   <https://platform.openai.com/docs/api-reference/chat-streaming/streaming>
//
// Source-blind discipline: this spec asserts on the SDK-observed
// shape only. A regression in the gateway's deserializer or its
// response-projection layer would surface as `tool_calls ===
// undefined` on the SDK side.

const CALLER_PLAINTEXT = "sk-openai-tools-rt-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const TOOLS_PARAM = [
  {
    type: "function" as const,
    function: {
      name: "get_weather",
      description: "Get the current weather in a given location.",
      parameters: {
        type: "object",
        properties: {
          location: {
            type: "string",
            description: "The city and state, e.g. Beijing",
          },
          unit: {
            type: "string",
            enum: ["celsius", "fahrenheit"],
          },
        },
        required: ["location"],
      },
    },
  },
];

// Helper: a vanilla content response used for the readiness probe.
// The probe sends NO tools so we don't accidentally consume a
// scripted tool_calls response on a non-test call.
const READY_PROBE_BODY = {
  id: "chatcmpl-ready-probe",
  object: "chat.completion",
  created: 0,
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "ready" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
};

// Tool_calls non-streaming response — issue #220's customer contract.
const TOOL_CALLS_NONSTREAM_BODY = {
  id: "chatcmpl-tool-call-01",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: "call_abc123",
            type: "function",
            function: {
              name: "get_weather",
              arguments: '{"location":"Beijing","unit":"celsius"}',
            },
          },
        ],
      },
      finish_reason: "tool_calls",
    },
  ],
  usage: { prompt_tokens: 12, completion_tokens: 9, total_tokens: 21 },
};

// Streaming tool_calls — issue #202's contract. OpenAI's documented
// fragmenting: chunk 1 carries id/type/function.name + first
// arguments fragment; subsequent chunks carry arguments fragments
// only (same index, same id, no name re-sent). Terminal chunk
// carries the finish_reason.
const TOOL_CALLS_STREAM_EVENTS = [
  // Chunk 1 — role + first tool_calls element with id/type/name +
  // start of arguments.
  JSON.stringify({
    id: "chatcmpl-tool-stream-01",
