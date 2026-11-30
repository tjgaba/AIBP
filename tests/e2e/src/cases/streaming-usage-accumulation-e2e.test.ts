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

// E2E: streaming + usage accumulation accuracy.
//
// Per OpenAI's chat completions wire shape — when the caller sets
// `stream_options.include_usage = true`, the upstream emits a final
// SSE chunk with `choices: []` and a `usage` block summarising
// prompt / completion / total tokens
// (https://platform.openai.com/docs/api-reference/chat/streaming).
//
// One contract pinned here:
//
//   - Token usage is preserved end-to-end across the streaming path
//     and equals the non-streaming response's usage for the same
//     prompt against the same upstream.
//
// Why this matters: token counts feed billing. A regression that
// dropped the trailing usage-only chunk, or rewrote any of the
// three numeric fields between upstream and caller, would
// silently undercount or overcount real usage.
//
// Reference: OpenAI streaming API + the OpenAI Node SDK chunk type
// `ChatCompletionChunk` (which exposes `usage` directly).

const CALLER_PLAINTEXT = "sk-stream-usage-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Canonical usage values. Both the non-streaming response body and
// the streaming usage-only chunk emit identical numbers — equality
// across the two paths is then the cross-validation.
const PROMPT_TOKENS = 17;
const COMPLETION_TOKENS = 23;
const TOTAL_TOKENS = PROMPT_TOKENS + COMPLETION_TOKENS;

const NON_STREAM_BODY = {
  id: "chatcmpl-non-stream-1",
  object: "chat.completion",
  created: Math.floor(Date.now() / 1000),
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "hello" },
      finish_reason: "stop",
    },
  ],
  usage: {
    prompt_tokens: PROMPT_TOKENS,
    completion_tokens: COMPLETION_TOKENS,
    total_tokens: TOTAL_TOKENS,
  },
};

const STREAM_EVENTS = [
  '{"id":"chatcmpl-stream-1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}],"usage":null}',
  '{"id":"chatcmpl-stream-1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}],"usage":null}',
  '{"id":"chatcmpl-stream-1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}',
  // Terminal usage-only chunk — choices array empty, usage populated.
  // This is the OpenAI shape when stream_options.include_usage=true.
  `{"id":"chatcmpl-stream-1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[],"usage":{"prompt_tokens":${PROMPT_TOKENS},"completion_tokens":${COMPLETION_TOKENS},"total_tokens":${TOTAL_TOKENS}}}`,
  "[DONE]",
];

describe("streaming usage accumulation e2e: stream final usage == non-stream usage", () => {
  let app: SpawnedApp | undefined;
  let nonStreamUpstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    nonStreamUpstream = await startOpenAiUpstream({
