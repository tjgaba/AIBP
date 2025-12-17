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
  waitForToken,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// #932 × AIBP-Cloud#947: on a streaming response with a mask-action PII
// guardrail, the wire chunks released to the client are masked — and the
// content handed to a `content_mode = full` exporter must be the SAME masked
// text. Pre-fix, the capture accumulator collected raw deltas and only the
// wire bytes were rewritten, so SLS received PII the client never saw. The
// email value is split across two SSE deltas so only the assembled (capture)
// text ever contains it whole — exactly the shape that leaked.

const CALLER_PLAINTEXT = "sk-content-capture-masked-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-content-capture-masked";

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const FULL_LOGSTORE = "full-events-masked";
const META_LOGSTORE = "meta-events-masked";

const EMAIL = "alice@example.com";
const MASK = "[EMAIL_REDACTED]";
const CHAT_PROMPT_TOKEN = "masked-chat-prompt-tok-1f2e3d";
const BRIDGE_PROMPT_TOKEN = "masked-bridge-prompt-tok-4c5b6a";
const DRAIN_TOKEN = "masked-drain-marker-tok-9a8b7c";

/** OpenAI chat chunks with the email split across two deltas (channel
 * reassembly): neither wire chunk carries the whole value; only the
 * assembled text does. */
function chatStreamEvents(marker: string): string[] {
  const split = EMAIL.indexOf("@") + 2; // "alice@e" | "xample.com"
  return [
    JSON.stringify({
      id: "mock-masked-1",
      object: "chat.completion.chunk",
      model: "mock-model",
      choices: [{ index: 0, delta: { role: "assistant" } }],
    }),
    JSON.stringify({
      id: "mock-masked-1",
      object: "chat.completion.chunk",
      model: "mock-model",
      choices: [{ index: 0, delta: { content: `${marker} reach me at ${EMAIL.slice(0, split)}` } }],
    }),
    JSON.stringify({
      id: "mock-masked-1",
      object: "chat.completion.chunk",
      model: "mock-model",
      choices: [
        { index: 0, delta: { content: `${EMAIL.slice(split)} thanks` }, finish_reason: "stop" },
      ],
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

