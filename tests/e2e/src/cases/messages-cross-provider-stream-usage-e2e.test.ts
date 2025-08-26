import { createHash } from "node:crypto";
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

// E2E regression for AIBP-Cloud#790: Anthropic /v1/messages STREAMING
// through an OpenAI-protocol provider recorded prompt_tokens=0 /
// completion_tokens=0 — the translated upstream request carried
// `stream: true` without `stream_options: {include_usage: true}`, so
// OpenAI-protocol upstreams never attached usage to the stream.
//
// Post-fix contracts exercised here against a real `aibp` binary:
//  1. The outbound (translated) request carries the injected
//     stream_options.
//  2. The terminal usage-only frame (OpenAI's real include_usage shape:
//     empty `choices` + `usage`, AFTER the stop chunk) feeds the token
//     metrics — pre-fix these stayed 0 because the SSE pump stopped at
//     the stop chunk.
//  3. The client-visible Anthropic SSE carries the real counts in the
//     closing `message_delta.usage` (pre-fix: output_tokens 0).
//  4. An upstream that IGNORES stream_options still produces a
//     well-formed Anthropic close (message_delta + message_stop) at
//     stream end.

const CALLER_PLAINTEXT = "sk-issue-790-regression";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PROMPT_TOKENS = 17;
const COMPLETION_TOKENS = 23;

function chunk(json: Record<string, unknown>): string {
  return JSON.stringify({
    id: "chatcmpl-issue790",
    object: "chat.completion.chunk",
    created: 1765000000,
    model: "mog-6",
    ...json,
  });
}

// OpenAI's real include_usage stream shape: content → stop chunk
// (no usage) → usage-only frame with empty choices → [DONE].
const STREAM_WITH_TRAILING_USAGE = [
  chunk({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: { content: "hello from mog-6" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
  chunk({
    choices: [],
    usage: {
      prompt_tokens: PROMPT_TOKENS,
      completion_tokens: COMPLETION_TOKENS,
      total_tokens: PROMPT_TOKENS + COMPLETION_TOKENS,
    },
  }),
  "[DONE]",
];

// An upstream that ignores stream_options: stop chunk, no usage, ever.
const STREAM_NO_USAGE = [
  chunk({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: { content: "hello from mog-6" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
  "[DONE]",
];

async function postMessages(proxyUrl: string, model: string): Promise<Response> {
  return fetch(`${proxyUrl}/v1/messages`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
