import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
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

// E2E for the RESPONSE direction of the `/v1/responses` → chat-completions
// bridge.
//
// Two contracts are pinned here.
//
// 1. A chat upstream's chain-of-thought reaches the caller. Reasoning models
//    served over the OpenAI-compatible chat wire report their thinking as
//    `delta.reasoning_content` (streaming) / `message.reasoning_content`
//    (non-streaming). The bridge used to drop it on the floor, so a Codex-CLI
//    user talking to such a model through `/v1/responses` saw the answer with
//    no reasoning at all, while the same model over `/v1/chat/completions`
//    showed it. It now renders as a `reasoning` output item carrying a
//    `summary_text` part, ahead of the message item, with the Responses-API
//    reasoning event sequence in the streaming case.
//
// 2. The usage a client reads is the usage the gateway records. When a
//    bridged stream ends with no upstream usage frame, the gateway counts the
//    tokens locally; it used to hand the client an all-zero `usage` block
//    while billing the estimate, which is irreconcilable from the caller's
//    side.
//
// The bridge is reached by declaring an EMPTY `apis` map on the provider key:
// that is the operator saying "this OpenAI-compatible endpoint has no
// `/v1/responses`", which is exactly the deployment (a vLLM / SGLang / vendor
// relay serving chat only) these contracts matter for.

const CALLER_PLAINTEXT = "sk-responses-bridge-reasoning";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const META_LOGSTORE = "bridge-reasoning-events";

const REASONING_A = "Let me work through it. ";
const REASONING_B = "Seven sixes are forty-two.";
const ANSWER = "42";

/** Chat SSE: reasoning deltas, then content, then finish + usage. */
const CHAT_STREAM_REASONING = [
  JSON.stringify({
    id: "chatcmpl-reason-1",
    object: "chat.completion.chunk",
    model: "relay-reasoner",
    choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-reason-1",
    object: "chat.completion.chunk",
    model: "relay-reasoner",
    choices: [
      { index: 0, delta: { reasoning_content: REASONING_A }, finish_reason: null },
    ],
  }),
  JSON.stringify({
    id: "chatcmpl-reason-1",
    object: "chat.completion.chunk",
    model: "relay-reasoner",
    choices: [
      { index: 0, delta: { reasoning_content: REASONING_B }, finish_reason: null },
    ],
  }),
  JSON.stringify({
    id: "chatcmpl-reason-1",
    object: "chat.completion.chunk",
    model: "relay-reasoner",
    choices: [{ index: 0, delta: { content: ANSWER }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-reason-1",
    object: "chat.completion.chunk",
    model: "relay-reasoner",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
  }),
  JSON.stringify({
    id: "chatcmpl-reason-1",
    object: "chat.completion.chunk",
    model: "relay-reasoner",
    choices: [],
    usage: {
      prompt_tokens: 9,
      completion_tokens: 21,
      total_tokens: 30,
      completion_tokens_details: { reasoning_tokens: 15 },
    },
  }),
  "[DONE]",
];

/** Chat non-streaming 200 carrying `message.reasoning_content`. */
const CHAT_NON_STREAM_REASONING = {
  id: "chatcmpl-reason-2",
  object: "chat.completion",
  created: Math.floor(Date.now() / 1000),
  model: "relay-reasoner",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: ANSWER,
        reasoning_content: REASONING_A + REASONING_B,
      },
      finish_reason: "stop",
    },
  ],
  usage: {
    prompt_tokens: 9,
    completion_tokens: 21,
    total_tokens: 30,
    completion_tokens_details: { reasoning_tokens: 15 },
  },
};

/**
 * Chat SSE from a relay that ignores `stream_options.include_usage`: content,
 * a finish chunk, and no usage frame ever.
 *
 * The expected counts are ground truth from the de-facto OpenAI counting
 * scheme (https://github.com/openai/openai-cookbook — "How to count tokens"),
 * NOT read off the gateway: per message 3 tokens + its text, +3 reply
 * priming, plain-text counting on the completion side. The upstream model
 * name is deliberately non-OpenAI so the fallback `cl100k_base` encoding
