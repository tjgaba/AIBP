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

// E2E for the REQUEST direction of the `/v1/responses` → chat-completions
// bridge, plus the sibling usage gap on the bridged `/v1/messages` path.
//
// Three contracts are pinned here.
//
// 1. Multimodal input reaches the upstream. The bridge used to extract only
//    `.text` from each Responses content slot, so an `input_image` part
//    vanished and the model answered a question about an image it had never
//    been sent — no error, just a wrong answer.
//
// 2. `text.format` reaches the upstream as `response_format`. The whole
//    `text` object used to be dropped, so a caller that asked for a JSON
//    schema got prose.
//
// 3. The usage a `/v1/messages` client reads is the usage the gateway
//    records. When a bridged reply carries no upstream usage, the gateway
//    counts the tokens locally; it used to hand the client zeros while
//    billing the estimate, which is irreconcilable from the caller's side.
//    Same gap the bridged `/v1/responses` path was fixed for.
//
// The bridge is reached by declaring an EMPTY `apis` map on the provider
// key: the operator saying "this OpenAI-compatible endpoint has no
// `/v1/responses`", which is the deployment (a vLLM / SGLang / vendor relay
// serving chat only) these contracts matter for. `/v1/messages` bridges
// whenever the provider is not Anthropic.

const CALLER_PLAINTEXT = "sk-responses-bridge-request-parity";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const META_LOGSTORE = "bridge-request-parity-events";

const IMAGE_URL = "https://example.com/cat.png";
const QUESTION = "what is in this image?";

const CHAT_NON_STREAM = {
  id: "chatcmpl-request-parity",
  object: "chat.completion",
  created: 1765000000,
  model: "relay-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: '{"animal":"cat"}' },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 11, completion_tokens: 5, total_tokens: 16 },
};

/** A chat reply with NO usage block at all — the estimate path. */
const CHAT_NON_STREAM_NO_USAGE = {
  id: "chatcmpl-msg-nousage",
  object: "chat.completion",
  created: 1765000000,
  model: "relay-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "Hello world" },
      finish_reason: "stop",
    },
  ],
};

/** A chat SSE relay that ignores `stream_options.include_usage`. */
const CHAT_STREAM_NO_USAGE = [
  JSON.stringify({
    id: "chatcmpl-msg-stream-nousage",
    object: "chat.completion.chunk",
    model: "relay-mini",
    choices: [{ index: 0, delta: { content: "Hello" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-msg-stream-nousage",
    object: "chat.completion.chunk",
    model: "relay-mini",
    choices: [{ index: 0, delta: { content: " world" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-msg-stream-nousage",
    object: "chat.completion.chunk",
    model: "relay-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
  }),
  "[DONE]",
];

function sseData(raw: string): Record<string, any>[] {
  return raw
    .split("\n")
    .filter((l) => l.startsWith("data: "))
    .map((l) => l.slice("data: ".length))
    .filter((p) => p !== "[DONE]")
    .map((p) => JSON.parse(p));
}

describe("bridged request direction: multimodal input, text.format, /v1/messages usage", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let chatUpstream: OpenAiUpstream | undefined;
  let msgUpstream: OpenAiUpstream | undefined;
