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

// E2E: a model's chain-of-thought survives a protocol translation in both
// directions (AIBP-Cloud#1784).
//
// 1. `/v1/messages` (Anthropic clients such as Claude Code) dispatched onto an
//    OpenAI-compatible reasoning upstream (DeepSeek-style
//    `reasoning_content`): the reasoning reaches the client as an Anthropic
//    `thinking` content block — first in the content, ahead of text and
//    tool_use — and, when the client replays that block in the next turn's
//    history, it reaches the upstream again as the assistant turn's
//    `reasoning_content`. Such upstreams require prior turns' reasoning back
//    on every tool-using turn, so the replay is what keeps a multi-turn agent
//    session working once the thinking reaches the client.
//
// 2. `/v1/chat/completions` dispatched onto an Anthropic upstream: Anthropic
//    `thinking` content blocks / `thinking_delta` events reach the client as
//    `reasoning_content`, the field OpenAI-compatible clients read reasoning
//    from.
//
// The upstream issues no signature for reasoning it reports as
// `reasoning_content`, so the Anthropic block carries `signature: ""`.
//
// 3. Anthropic's own API rejects a thinking block whose signature does not
//    verify, so a replayed unsigned block is dropped before a `/v1/messages`
//    request reaches it — per target, so a fail-over from another upstream
//    still lands — while another vendor's Anthropic-compatible endpoint
//    receives the history as the client sent it.

const CALLER = "sk-thinking-cross-protocol";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const REASONING_A = "The user wants a greeting. ";
const REASONING_B = "Keep it short.";
const ANSWER = "Hello!";

function chatCompletion(message: Record<string, unknown>, finish: string) {
  return {
    id: "chatcmpl-think",
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "deepseek-v4-pro",
    choices: [{ index: 0, message: { role: "assistant", ...message }, finish_reason: finish }],
    usage: { prompt_tokens: 12, completion_tokens: 20, total_tokens: 32 },
  };
}

function chatChunk(delta: Record<string, unknown>, finish: string | null = null) {
  return JSON.stringify({
    id: "chatcmpl-think-s",
    object: "chat.completion.chunk",
    model: "deepseek-v4-pro",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
}

// The first chunk carries nothing but reasoning — no role, no content.
const OPENAI_STREAM = [
  chatChunk({ reasoning_content: REASONING_A }),
  chatChunk({ reasoning_content: REASONING_B }),
  chatChunk({ content: ANSWER }),
  chatChunk({}, "stop"),
  JSON.stringify({
    id: "chatcmpl-think-s",
    object: "chat.completion.chunk",
    model: "deepseek-v4-pro",
    choices: [],
    usage: { prompt_tokens: 12, completion_tokens: 20, total_tokens: 32 },
  }),
  "[DONE]",
];

const ANTHROPIC_NON_STREAM = {
  id: "msg_think",
  type: "message",
  role: "assistant",
  model: "claude-sonnet-4-5",
  content: [
    { type: "thinking", thinking: "First idea.", signature: "sig-a" },
    { type: "redacted_thinking", data: "REDACTED_CIPHERTEXT" },
    { type: "thinking", thinking: "Second idea.", signature: "sig-b" },
    { type: "text", text: ANSWER },
  ],
  stop_reason: "end_turn",
  usage: { input_tokens: 10, output_tokens: 30 },
};

const ANTHROPIC_STREAM = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_think_s",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-sonnet-4-5",
      stop_reason: null,
      usage: { input_tokens: 10, output_tokens: 1 },
    },
  }),
  JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "thinking", thinking: "", signature: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "thinking_delta", thinking: "Streamed " },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "thinking_delta", thinking: "thought." },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "signature_delta", signature: "SIGNATURE_BYTES" },
  }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  // A second thinking block: its text must start on a new line, exactly as
  // the non-streaming response joins two blocks.
  JSON.stringify({
    type: "content_block_start",
    index: 1,
    content_block: { type: "thinking", thinking: "", signature: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 1,
    delta: { type: "thinking_delta", thinking: "Second." },
  }),
  JSON.stringify({ type: "content_block_stop", index: 1 }),
  JSON.stringify({
    type: "content_block_start",
    index: 2,
    content_block: { type: "text", text: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 2,
    delta: { type: "text_delta", text: ANSWER },
  }),
  JSON.stringify({ type: "content_block_stop", index: 2 }),
  JSON.stringify({
    type: "message_delta",
    delta: { stop_reason: "end_turn" },
    usage: { output_tokens: 30 },
  }),
  JSON.stringify({ type: "message_stop" }),
];

interface SseEvent {
  event: string;
  data: Record<string, any>;
}

function parseAnthropicSse(raw: string): SseEvent[] {
  const events: SseEvent[] = [];
  for (const frame of raw.split("\n\n")) {
    const lines = frame.split("\n");
