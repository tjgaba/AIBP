import { createHash, randomUUID } from "node:crypto";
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

// E2E for the raw-byte bound on a held-back stream. `max_buffer_bytes`
// counts generated content only (#513), but the hold-back keeps whole frames,
// so each hold-back also bounds the raw bytes it keeps at 128 times the cap.
//
//  - A stream of frames that carry no content (pings, empty deltas,
//    keep-alives, base64 image previews) past that bound is a buffer-exceeded
//    event, honouring `on_buffer_exceeded`: fail_closed refuses, fail_open
//    releases unscanned.
//  - An ordinary token-by-token text stream still trips on the content cap:
//    content exactly at the cap is scanned and released, one byte more trips.
//  - So does one whose framing runs at ~100× its content, as OpenAI streams
//    of CJK text do (~75×): on the routes that measure the upstream's own
//    frames, the raw bound must not cut it before the content cap.
//
// Every stream ends with an email the guardrail masks whenever it scans, so a
// masked email proves nothing tripped and a raw one proves the stream went out
// unscanned.

const CALLER = "sk-stream-raw-hold-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CAP = 1_000;
// Comfortably past the raw bound (128 × CAP = 128 000 bytes).
const RAW_TARGET = 3 * 128 * CAP;
const EMAIL = "raw-probe@example.com";
const MASKED = "[EMAIL_REDACTED]";
const TAIL = `reach me at ${EMAIL}`;

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-raw",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });

const repeatToBytes = (frame: string, bytes: number) =>
  Array.from({ length: Math.ceil(bytes / frame.length) }, () => frame);

// Chat: empty deltas, which the typed routes still hold as chunks.
const CHAT_CONTENT_FREE = [
  chatChunk({ role: "assistant" }),
  ...repeatToBytes(chatChunk({}), RAW_TARGET),
  chatChunk({ content: TAIL }),
  chatChunk({}, "stop"),
  "[DONE]",
];

// Bridged `/v1/responses`: the bridge holds the Responses events it encodes,
// and an empty delta encodes to none, so its content-free frames are tool
// calls with no arguments — each opens an output item.
const CHAT_EMPTY_TOOL_CALLS = [
  chatChunk({ role: "assistant" }),
  ...Array.from({ length: 1_000 }, (_, i) =>
    chatChunk({
      tool_calls: [{ index: i, id: `call_${i}`, type: "function", function: { name: "noop", arguments: "" } }],
    }),
  ),
  chatChunk({ content: TAIL }),
  chatChunk({}, "stop"),
  "[DONE]",
];

// Bridged `/v1/responses` whose upstream ends without a finish or usage
// chunk: the bridge closes the response itself. `response.created` and
// `response.in_progress` echo the request's `instructions`, together under the
// raw bound; the terminal event the bridge adds echoes them a third time and
// carries the stream past it.
const CHAT_NO_FINISH = [chatChunk({ role: "assistant" }), chatChunk({ content: TAIL })];
const LONG_INSTRUCTIONS = `Be brief. ${"i".repeat(50 * CAP)}`;

// Token-by-token text whose content totals `bytes`, ending with TAIL.
const tokens = (bytes: number) => {
  const filler = bytes - TAIL.length;
  return [
    ...Array.from({ length: Math.floor(filler / 4) }, () => "tok "),
    "x".repeat(filler % 4),
    TAIL,
  ].filter((t) => t.length > 0);
};

const chatText = (bytes: number) => [
  chatChunk({ role: "assistant" }),
  ...tokens(bytes).map((t) => chatChunk({ content: t })),
  chatChunk({}, "stop"),
  "[DONE]",
];

const anthropicFrame = (type: string, body: Record<string, unknown>) =>
  `event: ${type}\ndata: ${JSON.stringify({ type, ...body })}\n\n`;

const anthropicStream = (middle: string[], text: string[]) => [
  anthropicFrame("message_start", {
    message: {
      id: "msg_raw",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  ...middle,
  anthropicFrame("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
  ...text.map((t) =>
    anthropicFrame("content_block_delta", { index: 0, delta: { type: "text_delta", text: t } }),
  ),
  anthropicFrame("content_block_stop", { index: 0 }),
  anthropicFrame("message_delta", { delta: { stop_reason: "end_turn" }, usage: { output_tokens: 40 } }),
  anthropicFrame("message_stop", {}),
];

// Anthropic: `ping` events.
const ANTHROPIC_PINGS = anthropicStream(repeatToBytes(anthropicFrame("ping", {}), RAW_TARGET), [TAIL]);
const anthropicText = (bytes: number) => anthropicStream([], tokens(bytes));

// Responses: base64 image previews, which carry no generated text.
const B64 = "A".repeat(8_000);
const RESPONSES_PARTIAL_IMAGES = [
  JSON.stringify({
    type: "response.created",
    response: { id: "resp_raw", object: "response", status: "in_progress", model: "gpt-4o-mini", output: [] },
  }),
  ...Array.from({ length: Math.ceil(RAW_TARGET / B64.length) }, (_, i) =>
    JSON.stringify({
      type: "response.image_generation_call.partial_image",
      item_id: "ig_raw",
      output_index: 0,
      partial_image_index: i,
      partial_image_b64: B64,
    }),
  ),
  JSON.stringify({
    type: "response.output_text.delta",
    item_id: "msg_raw",
    output_index: 1,
    content_index: 0,
    delta: TAIL,
  }),
  JSON.stringify({
    type: "response.completed",
    response: {
