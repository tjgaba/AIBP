import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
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

// Request parameters are handled by what the target platform's contract
// defines: a field the target takes is written as the caller sent it (or
// into the slot of the same meaning), a field it cannot represent is
// dropped, a value illegal in the caller's own protocol is refused with a
// 400 naming it, and whatever the upstream answers comes back in full.

const CALLER_PLAINTEXT = "sk-param-contract";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

const LOGPROBS = {
  content: [{ token: "Hi", logprob: -0.25, bytes: [72, 105], top_logprobs: [] }],
  refusal: null,
};

// Two choices: the first with logprobs and a web-search annotation, the
// second a refusal next to a legacy function call.
const MULTI_CHOICE_REPLY = {
  id: "chatcmpl-multi",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: "Hi",
        refusal: null,
        annotations: [
          { type: "url_citation", url_citation: { url: "https://example.com", title: "ex", start_index: 0, end_index: 2 } },
        ],
      },
      logprobs: LOGPROBS,
      finish_reason: "stop",
    },
    {
      index: 1,
      message: {
        role: "assistant",
        content: null,
        refusal: "I can't help with that.",
        function_call: { name: "lookup", arguments: "{\"q\":\"x\"}" },
      },
      logprobs: null,
      finish_reason: "function_call",
    },
  ],
  usage: { prompt_tokens: 9, completion_tokens: 6, total_tokens: 15 },
};

function chunk(choices: unknown[]): string {
  return JSON.stringify({
    id: "chatcmpl-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o",
    choices,
  });
}

// Two interleaved choices: the first streams a legacy function call with
// logprobs, the second a refusal.
const MULTI_CHOICE_STREAM = [
  chunk([{ index: 0, delta: { role: "assistant", function_call: { name: "lookup", arguments: "" } }, logprobs: LOGPROBS, finish_reason: null }]),
  chunk([{ index: 1, delta: { role: "assistant", refusal: "I can't" }, logprobs: null, finish_reason: null }]),
  chunk([{ index: 0, delta: { function_call: { arguments: "{\"q\":\"x\"}" } }, logprobs: null, finish_reason: null }]),
  chunk([
    { index: 0, delta: {}, logprobs: null, finish_reason: "function_call" },
    { index: 1, delta: {}, logprobs: null, finish_reason: "stop" },
  ]),
  "[DONE]",
];

const ARRAY_CONTENT_REPLY = {
  id: "chatcmpl-array",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "magistral",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: [{ type: "text", text: "from parts" }] },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};

const PLAIN_REPLY = {
  id: "chatcmpl-plain",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o",
  choices: [{ index: 0, message: { role: "assistant", content: "backup" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};

const UPSTREAM_ERROR_MESSAGE = "The model `ghost` does not exist or you do not have access to it.";

const EMBEDDING_REPLY = {
  object: "list",
  model: "text-embedding-3-small",
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
  usage: { prompt_tokens: 3, total_tokens: 3 },
};

const WEATHER_FUNCTION = {
  name: "get_weather",
  description: "Current weather for a city",
  parameters: {
    type: "object",
    properties: { city: { type: "string" } },
    required: ["city"],
  },
};

// A legacy function-calling conversation: the caller's earlier call and
// its `function` result, then a new question.
const LEGACY_REQUEST = {
  messages: [
    { role: "user", content: "Weather in Paris?" },
    { role: "assistant", content: null, function_call: { name: "get_weather", arguments: "{\"city\":\"Paris\"}" } },
    { role: "function", name: "get_weather", content: "sunny" },
    { role: "user", content: "And in Rome?" },
  ],
  functions: [WEATHER_FUNCTION],
  function_call: "auto",
};

const ANTHROPIC_TOOL_USE_REPLY = {
  id: "msg_legacy",
  type: "message",
  role: "assistant",
  model: "claude-sonnet-4-5",
  content: [{ type: "tool_use", id: "toolu_rome", name: "get_weather", input: { city: "Rome" } }],
  stop_reason: "tool_use",
  usage: { input_tokens: 20, output_tokens: 8 },
};

function sseFrame(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

const ANTHROPIC_TOOL_USE_STREAM = [
  sseFrame("message_start", {
    type: "message_start",
    message: { id: "msg_s", type: "message", role: "assistant", model: "claude-sonnet-4-5", content: [], stop_reason: null, usage: { input_tokens: 20, output_tokens: 1 } },
  }),
  sseFrame("content_block_start", {
    type: "content_block_start",
    index: 0,
    content_block: { type: "tool_use", id: "toolu_rome", name: "get_weather", input: {} },
  }),
  sseFrame("content_block_delta", {
    type: "content_block_delta",
    index: 0,
    delta: { type: "input_json_delta", partial_json: "{\"city\":" },
  }),
  sseFrame("content_block_delta", {
