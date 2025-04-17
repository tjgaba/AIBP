import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  invokeChunk,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed Claude-on-Bedrock reply carries its reasoning, on every
// client protocol, just as the same reply does when it is not streamed.
//
// Streaming Bedrock chat goes through ConverseStream, whose reasoning
// arrives as `contentBlockDelta.reasoningContent` events with no
// `contentBlockStart` before them. The event sequence below follows one
// captured from `us.anthropic.claude-haiku-4-5-20251001-v1:0` (thinking
// budget 1024): reasoning text deltas on block 0, the last one empty, then
// a signature-only delta. The text is shortened and the signature replaced
// with a marker; a redacted-reasoning block is added so the spec can show
// that ciphertext stays out of the reply, as it does when not streamed.
//
// `/v1/messages` is the exception: it reaches Claude on Bedrock through
// InvokeModelWithResponseStream, in the Anthropic wire, so the signature
// and the redacted block come back to the caller as Claude sent them — an
// Anthropic client replays both on its next turn.

const CALLER_PLAINTEXT = "sk-bedrock-stream-reasoning";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const MODEL = "bedrock-claude-reasoning";

const REASONING_DELTAS = ["17", " * 23", "\n\nBreak it down:\n17 * 20", " + 17 * 3", "\n= 340 + 51", "\n= 391", ""];
const REASONING = REASONING_DELTAS.join("");
const ANSWER_DELTAS = ["17", " × 23 = 391"];
const ANSWER = ANSWER_DELTAS.join("");
const SIGNATURE = "SIGNATURE_FIXTURE_c41f";
const REDACTED = Buffer.from("REDACTED_FIXTURE_9b2e").toString("base64");

const CONVERSE_STREAM = eventStream([
  ["messageStart", { role: "assistant" }],
  ...REASONING_DELTAS.map(
    (text): [string, unknown] => [
      "contentBlockDelta",
      { contentBlockIndex: 0, delta: { reasoningContent: { text } } },
    ],
  ),
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { reasoningContent: { signature: SIGNATURE } } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["contentBlockDelta", { contentBlockIndex: 1, delta: { reasoningContent: { redactedContent: REDACTED } } }],
  ["contentBlockStop", { contentBlockIndex: 1 }],
  ...ANSWER_DELTAS.map(
    (text): [string, unknown] => ["contentBlockDelta", { contentBlockIndex: 2, delta: { text } }],
  ),
  ["contentBlockStop", { contentBlockIndex: 2 }],
  ["messageStop", { stopReason: "end_turn" }],
  [
    "metadata",
    { usage: { inputTokens: 46, outputTokens: 119, totalTokens: 165 }, metrics: { latencyMs: 1045 } },
  ],
]);

// The same reply as InvokeModelWithResponseStream streams it.
const INVOKE_STREAM = Buffer.concat(
  [
    {
      type: "message_start",
      message: {
        id: "msg_bdrk_reasoning",
        type: "message",
        role: "assistant",
        model: "claude-haiku-4-5-20251001",
        content: [],
        stop_reason: null,
        usage: { input_tokens: 46, output_tokens: 1 },
      },
    },
    { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "", signature: "" } },
    ...REASONING_DELTAS.map((thinking) => ({
      type: "content_block_delta",
      index: 0,
      delta: { type: "thinking_delta", thinking },
    })),
    { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: SIGNATURE } },
    { type: "content_block_stop", index: 0 },
    { type: "content_block_start", index: 1, content_block: { type: "redacted_thinking", data: REDACTED } },
    { type: "content_block_stop", index: 1 },
    { type: "content_block_start", index: 2, content_block: { type: "text", text: "" } },
    ...ANSWER_DELTAS.map((text) => ({
      type: "content_block_delta",
      index: 2,
      delta: { type: "text_delta", text },
    })),
    { type: "content_block_stop", index: 2 },
    { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 119 } },
    { type: "message_stop" },
  ].map(invokeChunk),
);

// The same reply as Bedrock `/invoke` returns it when not streamed.
const INVOKE_REPLY = {
