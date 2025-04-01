import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `observability.access_log` is the switch for the access log.
// Off, a gateway logging at `info` writes no access-log line for any
// request — buffered, streamed, or refused before a handler — while its
// other `info` lines, including the ones those same requests produce,
// still appear. Left at its default, the same requests each write one.

const ACCESS_LINE = "proxy request completed";
const CALLER_PLAINTEXT = "sk-access-log-switch-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const MODEL = "access-log-switch-e2e";
const STREAM_MODEL = "access-log-switch-stream-e2e";

const CHAT_COMPLETION = {
  id: "chatcmpl-access-log-switch",
  object: "chat.completion",
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};
const STREAM_EVENTS = [
  JSON.stringify({
    id: "chatcmpl-access-log-switch",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { content: "hi" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-access-log-switch",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
  }),
  "[DONE]",
];

interface Sent {
  buffered: string;
  streamed: string;
  refused: string;
}

async function chat(app: SpawnedApp, body: string): Promise<{ status: number; requestId: string }> {
  const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" },
    body,
  });
  await res.text();
  return { status: res.status, requestId: res.headers.get("x-aibp-request-id") ?? "" };
}

/** Drive one request of each kind and return their request ids. */
async function drive(app: SpawnedApp): Promise<Sent> {
  const messages = [{ role: "user", content: "hello" }];
  const buffered = await chat(app, JSON.stringify({ model: MODEL, messages }));
  expect(buffered.status).toBe(200);
