import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a turn that called tools finishes as a tool-calling turn even when an
// OpenAI-compatible upstream ends it with the generic `stop`.
//
// Gemini's OpenAI-compatible endpoint does exactly that: the stream below
// follows one captured from Google AI Studio (`gemini-3.6-flash`, two
// parallel calls), where each chunk carries one whole call with no `index`
// and the turn closes with `finish_reason: "stop"` (the thought signature is
// replaced with a marker). A client that runs tools on `tool_calls`, or on
// the `tool_use` stop reason of `/v1/messages`, would otherwise stop instead
// of calling the tools. Other terminal reasons are not rewritten: a turn cut
// off by the token limit still says so.

const CALLER_PLAINTEXT = "sk-tool-call-finish-reason";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const TRUNCATE = "truncated tool call please";

function chunk(delta: Record<string, unknown>, finishReason?: string): string {
  return JSON.stringify({
    choices: [
      {
        delta: { role: "assistant", ...delta },
        ...(finishReason ? { finish_reason: finishReason } : {}),
        index: 0,
      },
    ],
    created: 1791854951,
    id: "ZYnNas-XL_fyqtsPzceKiA8",
    model: "gemini-3.6-flash",
    object: "chat.completion.chunk",
  });
}

function call(id: string, location: string, extra: Record<string, unknown> = {}) {
  return {
    ...extra,
    function: { arguments: JSON.stringify({ location }), name: "get_weather" },
    id,
    type: "function",
  };
}

const PARIS = call("call_121133", "Paris", {
  extra_content: { google: { thought_signature: "THOUGHT_SIGNATURE_FIXTURE" } },
});
const ROME = call("call_121134", "Rome");

function sse(events: string[]): string {
  return [...events, "[DONE]"].map((e) => `data: ${e}\n\n`).join("");
}

const PARALLEL_STREAM = sse([
  chunk({ tool_calls: [PARIS] }),
  chunk({ tool_calls: [ROME] }),
  chunk({}, "stop"),
]);
const TRUNCATED_STREAM = sse([chunk({ tool_calls: [PARIS] }), chunk({}, "length")]);

const PARALLEL_REPLY = {
  id: "ZYnNas-XL_fyqtsPzceKiA9",
  object: "chat.completion",
  created: 1791854951,
  model: "gemini-3.6-flash",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: null, tool_calls: [PARIS, ROME] },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 30, completion_tokens: 20, total_tokens: 50 },
};

const PROMPT = "Weather in Paris and Rome? Call get_weather for each, in parallel.";
const WEATHER_PARAMS = {
  type: "object",
  properties: { location: { type: "string" } },
  required: ["location"],
};
const CHAT_TOOLS = [{ type: "function", function: { name: "get_weather", parameters: WEATHER_PARAMS } }];
const MESSAGES_TOOLS = [{ name: "get_weather", input_schema: WEATHER_PARAMS }];
const RESPONSES_TOOLS = [{ type: "function", name: "get_weather", parameters: WEATHER_PARAMS }];

// One Model per provider that reaches the upstream through the OpenAI bridge.
const MODELS = [
  ["google", "finish-gemini", "gemini-3.6-flash"],
