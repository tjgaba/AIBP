import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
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
import { startMockOtlp, type CapturedSpan, type MockOtlp } from "../harness/otlp-mock.js";
import { startMockDatadog, waitForDatadogLog, type MockDatadog } from "../harness/datadog-mock.js";

// E2E for ticket-analysis#1051: under `content_mode: full` the OTLP export's
// `gen_ai.output.messages` reports what the caller received the way the
// OpenTelemetry GenAI conventions (v1.41) shape it — one assistant message
// whose ordered parts keep reasoning, text and tool calls apart — and
// `gen_ai.tool.definitions` carries each tool's description and parameter
// schema. Driven through every family that carries an assistant turn, both
// streamed and buffered, both served natively and bridged from another
// protocol, against a real `aibp` binary and mock upstreams.
//
// An Aliyun-SLS and a Datadog exporter in full mode ride alongside with the
// same cap, and must carry exactly the same structured content: SLS as
// `input_messages` / `system_instructions` / `tool_definitions` /
// `output_messages` JSON strings, Datadog under the conventions' own names
// as nested JSON — and neither the flat prompt/response fields.

const CALLER = "sk-otlp-structured-output";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "structured-output";
const CONTENT_MAX_BYTES = 65536;
const SYSTEM = "Answer tersely.";

/** Each structured content attribute, and the SLS field that carries it. */
const CONTENT_FIELDS = [
  ["gen_ai.input.messages", "input_messages"],
  ["gen_ai.system_instructions", "system_instructions"],
  ["gen_ai.tool.definitions", "tool_definitions"],
  ["gen_ai.output.messages", "output_messages"],
] as const;

const REASONING = "The user wants the weather. ";
const ANSWER = "Checking the weather.";
const TOOL = "get_weather";
const ARGS = { city: "Paris" };

const CHAT_TOOLS = [
  {
    type: "function",
    function: {
      name: TOOL,
      description: "Look up the current weather",
      parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
    },
  },
];
const ANTHROPIC_TOOLS = [
  {
    name: TOOL,
    description: "Look up the current weather",
    input_schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
];

const EXPECTED_PARTS = [
  { type: "reasoning", content: REASONING },
  { type: "text", content: ANSWER },
  { type: "tool_call", id: "call_wx", name: TOOL, arguments: ARGS },
];

function chatChunk(delta: Record<string, unknown>, extra: Record<string, unknown> = {}): string {
  return JSON.stringify({
    id: "chatcmpl-structured",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: null }],
    ...extra,
  });
}

/** A chat stream: reasoning, then text, then one tool call in two pieces. */
const CHAT_STREAM = [
  chatChunk({ role: "assistant", reasoning_content: REASONING }),
  chatChunk({ content: ANSWER }),
  chatChunk({
    tool_calls: [
      { index: 0, id: "call_wx", type: "function", function: { name: TOOL, arguments: '{"city":' } },
    ],
  }),
  chatChunk({ tool_calls: [{ index: 0, function: { arguments: '"Paris"}' } }] }),
  JSON.stringify({
    id: "chatcmpl-structured",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
  }),
  JSON.stringify({
    id: "chatcmpl-structured",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [],
    usage: { prompt_tokens: 9, completion_tokens: 12, total_tokens: 21 },
  }),
  "[DONE]",
];

const CHAT_BODY = {
  id: "chatcmpl-structured-2",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        reasoning_content: REASONING,
        content: ANSWER,
        tool_calls: [
          { id: "call_wx", type: "function", function: { name: TOOL, arguments: JSON.stringify(ARGS) } },
        ],
      },
      finish_reason: "tool_calls",
    },
  ],
  usage: { prompt_tokens: 9, completion_tokens: 12, total_tokens: 21 },
};

const sse = (event: string, data: unknown) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

/** An Anthropic stream: thinking (signed), a redacted block, text, tool_use. */
const ANTHROPIC_STREAM = [
  sse("message_start", {
    type: "message_start",
    message: {
      id: "msg_structured",
      type: "message",
      role: "assistant",
      model: "claude-sonnet-4-5",
