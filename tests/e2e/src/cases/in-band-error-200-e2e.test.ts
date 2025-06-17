import { createHash, randomUUID } from "node:crypto";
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
import type { OpenAiUpstreamOptions } from "../harness/upstream-openai.js";

// An upstream that answers HTTP 200 and reports a failure in the body.
//
// OpenRouter does this when the provider it routed to fails: a non-stream
// answer is a bare `{"error":{...}}` object, and a stream sends keep-alive
// comments and then one chunk carrying `"choices": []` beside a top-level
// `error`. Both are upstream failures: the caller is told so with the status
// the embedded code maps to, and the usage row names the failure as the
// upstream's in-band error, with the provider's own message.
//
// An `error` that reports nothing (`{}`) beside a normal answer is not a
// failure; some OpenAI-compatible servers send one on every success.
//
// Observed through the SLS exporter, which receives the usage row as the
// control plane does.

const CALLER_PLAINTEXT = "sk-in-band-error-200";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "in-band-200-proj";
const LOGSTORE = "in-band-200-store";

const PROVIDER_MESSAGE = "Upstream error from Phala: the provider is unavailable";
const PROVIDER_ERROR = {
  code: 502,
  message: PROVIDER_MESSAGE,
  metadata: { error_type: "provider_unavailable" },
};

const KEEP_ALIVE = ": OPENROUTER PROCESSING\n\n";

function errorChunk(withId: boolean): string {
  const chunk: Record<string, unknown> = {
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "qwen/qwen-2.5-7b-instruct",
    provider: "Phala",
    choices: [],
    error: PROVIDER_ERROR,
  };
  if (withId) chunk.id = "gen-in-band";
  return `data: ${JSON.stringify(chunk)}\n\n`;
}

const ANSWER = "a plain answer";

function okChunk(delta: Record<string, unknown>, finish: string | null = null): string {
  return JSON.stringify({
    id: "chatcmpl-ok",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "relay-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
    error: {},
  });
}

const EMPTY_ERROR_STREAM: OpenAiUpstreamOptions = {
  streamEvents: [okChunk({ role: "assistant", content: ANSWER }), okChunk({}, "stop"), "[DONE]"],
};

interface Seeded {
  upstream: OpenAiUpstreamOptions;
  /** `chat` and `responses-native` keys declare the upstream's own
   *  `/v1/responses`; `responses-bridge` ones do not, so that surface is
   *  translated through chat. */
  kind: "chat" | "responses-native" | "responses-bridge" | "anthropic";
}

const MODELS: Record<string, Seeded> = {
  "ib-chat-ns": { upstream: { nonStreamBody: { error: PROVIDER_ERROR } }, kind: "chat" },
  "ib-chat-stream-id": {
    upstream: { rawStreamFrames: [KEEP_ALIVE, KEEP_ALIVE, errorChunk(true)] },
    kind: "chat",
  },
  "ib-chat-stream-no-id": {
    upstream: { rawStreamFrames: [KEEP_ALIVE, KEEP_ALIVE, errorChunk(false)] },
    kind: "chat",
  },
  "ib-embed-ns": { upstream: { nonStreamBody: { error: PROVIDER_ERROR } }, kind: "chat" },
  "ib-responses-bridge-ns": {
    upstream: { nonStreamBody: { error: PROVIDER_ERROR } },
    kind: "responses-bridge",
  },
  "ib-messages-native-ns": {
    upstream: {
      nonStreamBody: {
        type: "error",
        error: { type: "overloaded_error", message: "Overloaded right now" },
      },
    },
    kind: "anthropic",
  },
  "ib-responses-native-failed-ns": {
    upstream: {
      nonStreamBody: {
        id: "resp_failed",
        object: "response",
        status: "failed",
        model: "gpt-4o",
        output: [],
        error: { code: "server_error", message: PROVIDER_MESSAGE },
        usage: { input_tokens: 7, output_tokens: 2, total_tokens: 9 },
      },
    },
    kind: "responses-native",
  },
  "ib-responses-native-bare-ns": {
    upstream: { nonStreamBody: { error: PROVIDER_ERROR } },
    kind: "responses-native",
  },
  "ib-responses-native-ok-ns": {
    upstream: {
