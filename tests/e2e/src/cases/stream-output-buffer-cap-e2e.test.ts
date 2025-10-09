import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  completeLines,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLines,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for what an output guardrail's `max_buffer_bytes` measures while a
// streamed response is held back for inspection (#513), and for
// `on_buffer_exceeded` on every route that holds one back.
//
// The cap counts the model-generated content held — assistant text,
// reasoning, and tool-call arguments — and never the SSE/JSON framing
// around it, the same way on every route:
//
//  - a stream whose bulk is tool-call arguments, or reasoning, trips the cap
//    even though its assistant text alone stays well under it;
//  - a stream whose content stays under the cap is released and scanned as
//    before, however many frames (and so framing bytes) it takes to arrive.
//
// `on_buffer_exceeded: fail_open` releases what was held unscanned and
// streams the rest without an output scan — on `/v1/messages` and
// `/v1/responses` as on `/v1/chat/completions`. The observable is the mask:
// every stream ends with an email the guardrail masks whenever it scans, so
// a raw email proves the response went out unscanned, and a masked one
// proves the cap never tripped.

const CALLER = "sk-stream-buffer-cap-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CAP = 1_000;
const EMAIL = "cap-probe@example.com";
const MASKED = "[EMAIL_REDACTED]";
const TAIL = `reach me at ${EMAIL}`;
// 30 pieces of 100 bytes: three times the cap once counted.
const PIECES = Array.from({ length: 30 }, (_, i) => `${String(i).padStart(2, "0")}${"r".repeat(98)}`);

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-cap",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });

const CHAT_TOOL_HEAVY = [
  chatChunk({ role: "assistant" }),
  chatChunk({
    tool_calls: [
      { index: 0, id: "call_1", type: "function", function: { name: "record", arguments: "" } },
    ],
  }),
  ...PIECES.map((p) => chatChunk({ tool_calls: [{ index: 0, function: { arguments: p } }] })),
  chatChunk({}, "tool_calls"),
  "[DONE]",
];

const CHAT_REASONING_HEAVY = [
  chatChunk({ role: "assistant" }),
  ...PIECES.map((p) => chatChunk({ reasoning_content: p })),
  chatChunk({ content: TAIL }),
  chatChunk({}, "stop"),
  "[DONE]",
];

// ~600 bytes of text over 60 frames: the frames' own bytes exceed the cap,
// the text they carry does not.
const TEXT_SLICES = Array.from({ length: 60 }, () => "0123456789");
const UNDER_CAP_TEXT = TEXT_SLICES.join("");

const CHAT_TEXT_UNDER_CAP = [
  chatChunk({ role: "assistant" }),
  ...TEXT_SLICES.map((s) => chatChunk({ content: s })),
  chatChunk({ content: TAIL }),
  chatChunk({}, "stop"),
  "[DONE]",
];

const anthropicStream = (blocks: Array<{ kind: "thinking" | "text"; deltas: string[] }>) => [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_cap",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
