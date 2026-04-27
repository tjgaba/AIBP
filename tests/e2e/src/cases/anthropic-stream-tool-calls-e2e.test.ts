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

// E2E: an OpenAI-protocol client streaming from a Claude upstream receives the
// tool calls Claude makes. Claude streams a tool call as a `tool_use` content
// block — `content_block_start` carries its id and name, `input_json_delta`
// frames carry its arguments — and the client must see that as streamed
// `delta.tool_calls`: one index per call in the order they were made, the id,
// `type: "function"` and the name on a call's first fragment, the argument
// text after it, and `finish_reason: "tool_calls"`. Covered for the Anthropic
// Messages upstream, Claude on Vertex (`:streamRawPredict`, same event
// stream), and `/v1/responses` and `/v1/messages` to Vertex Claude, which
// reach the client through the same chunks.

const CALLER = "sk-anthropic-stream-tool-calls";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const WEATHER_ARGS = '{"city": "Paris", "unit": "celsius"}';

type Frame = Record<string, unknown>;

function messageStart(): Frame {
  return {
    type: "message_start",
    message: {
      id: "msg_stream_tools",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-sonnet-4-5",
      stop_reason: null,
      stop_sequence: null,
      usage: { input_tokens: 40, output_tokens: 1 },
    },
  };
}

function textBlock(index: number, text: string): Frame[] {
  return [
    { type: "content_block_start", index, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index, delta: { type: "text_delta", text } },
    { type: "content_block_stop", index },
  ];
}

function thinkingBlock(index: number, thinking: string): Frame[] {
  return [
    { type: "content_block_start", index, content_block: { type: "thinking", thinking: "", signature: "" } },
    { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking } },
    { type: "content_block_delta", index, delta: { type: "signature_delta", signature: "SIGNATURE_BYTES" } },
    { type: "content_block_stop", index },
  ];
}

// Claude opens a tool_use block with an empty `input` and an empty first
// fragment, then streams the JSON in pieces.
function toolUseBlock(index: number, id: string, name: string, args: string, pieces: number): Frame[] {
  const size = Math.ceil(args.length / pieces);
  const fragments = [""];
  for (let i = 0; i < args.length; i += size) fragments.push(args.slice(i, i + size));
  return [
    { type: "content_block_start", index, content_block: { type: "tool_use", id, name, input: {} } },
    ...fragments.map((partial_json) => ({
      type: "content_block_delta",
      index,
      delta: { type: "input_json_delta", partial_json },
    })),
    { type: "content_block_stop", index },
  ];
}

function anthropicStream(blocks: Frame[]): string[] {
  return [
    messageStart(),
    ...blocks,
    { type: "message_delta", delta: { stop_reason: "tool_use", stop_sequence: null }, usage: { output_tokens: 57 } },
    { type: "message_stop" },
  ].map((f) => `event: ${f.type}\ndata: ${JSON.stringify(f)}\n\n`);
}

const STREAMS = {
  single: anthropicStream(toolUseBlock(0, "toolu_weather", "get_weather", WEATHER_ARGS, 3)),
  parallel: anthropicStream([
    ...toolUseBlock(0, "toolu_weather", "get_weather", WEATHER_ARGS, 2),
    // A tool without parameters: Claude streams no argument text for it.
    ...toolUseBlock(1, "toolu_time", "get_time", "", 0),
  ]),
  textThenTool: anthropicStream([
    ...textBlock(0, "Let me check the weather."),
    ...toolUseBlock(1, "toolu_weather", "get_weather", WEATHER_ARGS, 4),
  ]),
  thinkingThenTool: anthropicStream([
    ...thinkingBlock(0, "The user wants the weather in Paris."),
    ...toolUseBlock(1, "toolu_weather", "get_weather", WEATHER_ARGS, 2),
  ]),
} as const;

const TOOLS = [
  {
    type: "function",
    function: {
      name: "get_weather",
      parameters: { type: "object", properties: { city: { type: "string" }, unit: { type: "string" } } },
    },
  },
  { type: "function", function: { name: "get_time", parameters: { type: "object", properties: {} } } },
];

interface AssembledCall {
  id?: string;
  type?: string;
  name?: string;
  arguments: string;
  firstFragment: Record<string, any>;
}

function parseChatSse(raw: string): Array<Record<string, any>> {
  return raw
    .split("\n")
