import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogstore,
  waitForToken,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// AIBP-Cloud#947: a `content_mode = full` exporter must capture the request
// prompt + response for /v1/responses and /v1/completions too — pre-fix those
// handlers fanned out with `content: None`, so SLS received metadata only even
// with "full (prompt + response)" selected in the console. This suite pins all
// four /v1/responses paths that carry content (verbatim non-streaming,
// verbatim streaming, cross-provider bridge non-streaming + streaming) plus
// /v1/completions, and that a `metadata_only` exporter still receives none.

const CALLER_PLAINTEXT = "sk-content-capture-947-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-content-capture-947";

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const FULL_LOGSTORE = "full-events-947";
const META_LOGSTORE = "meta-events-947";

// Unique tokens per scenario, planted in the request input and the mock
// upstream's output text.
const RESP_PROMPT_TOKEN = "responses-prompt-tok-1a2b3c";
const RESP_RESPONSE_TOKEN = "responses-response-tok-4d5e6f";
const RESP_STREAM_PROMPT_TOKEN = "responses-stream-prompt-tok-7a8b9c";
const RESP_STREAM_RESPONSE_TOKEN = "responses-stream-response-tok-0d1e2f";
const BRIDGE_PROMPT_TOKEN = "responses-bridge-prompt-tok-3a4b5c";
const BRIDGE_RESPONSE_TOKEN = "responses-bridge-response-tok-6d7e8f";
const BRIDGE_STREAM_PROMPT_TOKEN = "responses-bridge-stream-prompt-tok-9a0b1c";
const BRIDGE_STREAM_RESPONSE_TOKEN = "responses-bridge-stream-response-tok-2d3e4f";
const COMPLETIONS_PROMPT_TOKEN = "completions-prompt-tok-5a6b7c";
const COMPLETIONS_RESPONSE_TOKEN = "completions-response-tok-8d9e0f";

/** Responses-API non-streaming body carrying the response token. */
function responsesBody(text: string) {
  return {
    id: "resp_mock947",
    object: "response",
    status: "completed",
    model: "mock-model",
    output: [
      {
        type: "message",
        id: "msg_mock947",
        role: "assistant",
        content: [{ type: "output_text", text }],
      },
    ],
    usage: { input_tokens: 5, output_tokens: 3, total_tokens: 8 },
  };
}

/** Responses-API SSE events: the response token split across two deltas plus
 * the terminal `response.completed` carrying the full output + usage. */
function responsesStreamEvents(): string[] {
  const half = Math.floor(RESP_STREAM_RESPONSE_TOKEN.length / 2);
  return [
    JSON.stringify({
      type: "response.output_text.delta",
      delta: `streamed ${RESP_STREAM_RESPONSE_TOKEN.slice(0, half)}`,
    }),
    JSON.stringify({
      type: "response.output_text.delta",
      delta: RESP_STREAM_RESPONSE_TOKEN.slice(half),
    }),
    JSON.stringify({
      type: "response.completed",
      response: responsesBody(`streamed ${RESP_STREAM_RESPONSE_TOKEN}`),
    }),
    "[DONE]",
  ];
}

/** OpenAI chat-completions chunks for the cross-provider bridge stream. */
function bridgeStreamEvents(): string[] {
  return [
    JSON.stringify({
      id: "mock-bridge-1",
      object: "chat.completion.chunk",
      model: "mock-model",
      choices: [{ index: 0, delta: { role: "assistant" } }],
    }),
    JSON.stringify({
      id: "mock-bridge-1",
      object: "chat.completion.chunk",
      model: "mock-model",
      choices: [{ index: 0, delta: { content: `bridged ${BRIDGE_STREAM_RESPONSE_TOKEN}` } }],
    }),
    JSON.stringify({
      id: "mock-bridge-1",
      object: "chat.completion.chunk",
      model: "mock-model",
      choices: [{ index: 0, delta: { content: " done" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
    }),
    "[DONE]",
  ];
}

async function postJson(app: SpawnedApp, path: string, body: unknown): Promise<Response> {
  return fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

describe("sls content capture e2e (AIBP-Cloud#947): /v1/responses + /v1/completions", () => {
  let etcdReachable = false;
  let responsesUpstream: OpenAiUpstream | undefined;
  let responsesStreamUpstream: OpenAiUpstream | undefined;
  let bridgeUpstream: OpenAiUpstream | undefined;
  let bridgeStreamUpstream: OpenAiUpstream | undefined;
  let completionsUpstream: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  const apps: SpawnedApp[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
