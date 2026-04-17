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
import { decodedTextFor, startMockSls, type MockSls } from "../harness/sls-mock.js";

// E2E for AIBP-Cloud#1074: token metering for SSE + missing-usage upstreams.
//
// Contract pinned here: when an upstream (an OpenAI-compatible relay, an
// aborted stream, ...) never reports a `usage` block, the gateway counts
// tokens locally — prompt from the request, completion from the delivered
// output text — and the usage record is marked `usage_estimated`. When the
// upstream DOES report usage, its values win untouched (pinned by the Rust
// unit suite; this file covers the estimation-positive paths end-to-end).
// Estimation feeds telemetry (usage events → exporters, prometheus token
// counters, TPM accounting) AND, on a buffered reply, the client-visible
// `usage` block — the two are one number, because a caller told zero for a
// reply it can read has no way to reconcile that with what it is billed.
// A client-facing stream is still never given a usage frame it did not ask
// for: the estimate is only known once the stream has ended.
//
// Expected token values are ground truth from the de-facto OpenAI counting
// scheme (https://github.com/openai/openai-cookbook — "How to count tokens"):
// per message 3 tokens + the message's text, +3 reply priming; plain-text
// counting for the completion side. The seeded upstream model names are
// deliberately non-OpenAI so the fallback `cl100k_base` encoding applies:
//   "user" = 1 token, "hi" = 1 token, "Hello world" = 2 tokens
// → prompt for one user message "hi" = 3 + 1 + 1 + 3 = 8.
const EXPECTED_PROMPT_TOKENS = 8;
const EXPECTED_COMPLETION_TOKENS = 2; // "Hello world"

const CALLER_PLAINTEXT = "sk-usage-estimation-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const META_LOGSTORE = "est-meta-events";

// Chat SSE without any terminal usage chunk (relay behavior: ignores the
// gateway-injected stream_options.include_usage).
const CHAT_STREAM_EVENTS_NO_USAGE = [
  '{"id":"chatcmpl-est-1","object":"chat.completion.chunk","model":"relay-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
  '{"id":"chatcmpl-est-1","object":"chat.completion.chunk","model":"relay-mini","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}',
  '{"id":"chatcmpl-est-1","object":"chat.completion.chunk","model":"relay-mini","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}',
  '{"id":"chatcmpl-est-1","object":"chat.completion.chunk","model":"relay-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
  "[DONE]",
];

// Non-streaming chat 200 with NO usage block at all.
const CHAT_NON_STREAM_NO_USAGE = {
  id: "chatcmpl-est-2",
  object: "chat.completion",
  created: Math.floor(Date.now() / 1000),
  model: "relay-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "Hello world" },
      finish_reason: "stop",
    },
  ],
};

// Anthropic /v1/messages SSE where message_start has NO usage and no
// message_delta usage ever arrives (relay omits token accounting).
const MESSAGES_STREAM_EVENTS_NO_USAGE = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_est_1",
      role: "assistant",
      content: [],
      model: "relay-claude",
      stop_reason: null,
    },
  }),
  JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "Hello world" },
  }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_stop" }),
];

// /v1/responses SSE that aborts before any terminal `response.completed`
// event — no usage ever arrives; the deltas are the only output signal.
const RESPONSES_STREAM_EVENTS_NO_USAGE = [
  '{"type":"response.created","response":{"id":"resp_est_1"}}',
  '{"type":"response.output_text.delta","delta":"Hello"}',
  '{"type":"response.output_text.delta","delta":" world"}',
  "[DONE]",
];

describe("usage estimation e2e (AIBP-Cloud#1074): missing upstream usage is locally counted and flagged", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let chatStreamUpstream: OpenAiUpstream | undefined;
  let chatNonStreamUpstream: OpenAiUpstream | undefined;
  let chatAbortUpstream: OpenAiUpstream | undefined;
  let messagesUpstream: OpenAiUpstream | undefined;
  let responsesUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    chatStreamUpstream = await startOpenAiUpstream({
      streamEvents: CHAT_STREAM_EVENTS_NO_USAGE,
    });
    chatNonStreamUpstream = await startOpenAiUpstream({
      nonStreamBody: CHAT_NON_STREAM_NO_USAGE,
    });
    // Slow event pacing so the client can abort mid-stream with
    // chunks still pending upstream-side.
    chatAbortUpstream = await startOpenAiUpstream({
      streamEvents: CHAT_STREAM_EVENTS_NO_USAGE,
      eventDelayMs: 150,
    });
