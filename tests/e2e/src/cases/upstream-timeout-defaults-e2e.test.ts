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

// E2E for the deployment-wide request-timeout default
// (`upstream.timeout_ms` / `upstream.stream_timeout_ms`).
//
// Before this knob, a Model without `timeout` had NO deadline at all: an
// upstream that accepted the connection and then went silent forever held
// the request open indefinitely. Now every model inherits a deployment
// backstop, resolved model → group → `upstream.timeout_ms`:
//   - a model with neither its own `timeout` nor a group one times out at
//     the deployment default (non-streaming AND the streaming budget);
//   - `timeout: 0` on the model opts it out of the backstop entirely;
//   - an explicit model `timeout` beats the deployment default in both
//     directions;
//   - a group's `timeout` applies to members that don't set their own.
//
// The gateway surfaces an elapsed upstream deadline as 504.

const CALLER_PLAINTEXT = "sk-timeout-defaults-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Deployment default under test; upstream stalls are comfortably longer.
const DEFAULT_MS = 1500;
const STALL_MS = 8000;
const SLOW_OK_MS = 3000;

function reply(content: string): unknown {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: 0,
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

function chunk(content: string): string {
  return JSON.stringify({
    id: "evt",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { content }, finish_reason: null }],
  });
}

async function callChat(
  app: SpawnedApp,
  model: string,
  stream = false,
): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: "hi" }],
      ...(stream ? { stream: true } : {}),
    }),
  });
}

describe("deployment-wide upstream timeout default", () => {
  // App with a short deployment default — the subject under test.
  let app: SpawnedApp | undefined;
  // App with a long deployment default — proves the group-level fallback
  // (its 1.5s cut can only come from the group's own `timeout`).
  let grouped: SpawnedApp | undefined;
  let etcdReachable = false;

  let stalling: OpenAiUpstream | undefined;
  let slowOk: OpenAiUpstream | undefined;
  let streamStall: OpenAiUpstream | undefined;
  let groupStalling: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    stalling = await startOpenAiUpstream({
      responseDelayMs: STALL_MS,
      nonStreamBody: reply("stalled"),
    });
    slowOk = await startOpenAiUpstream({
      responseDelayMs: SLOW_OK_MS,
      nonStreamBody: reply("slow-ok"),
    });
    streamStall = await startOpenAiUpstream({
      // First chunk immediately, then a stall far past the default.
      eventDelayMs: STALL_MS,
      streamEvents: [chunk("first "), chunk("never "), "[DONE]"],
    });
    groupStalling = await startOpenAiUpstream({
      responseDelayMs: STALL_MS,
      nonStreamBody: reply("group-stalled"),
    });

    app = await spawnApp({ extra: { upstream: { timeout_ms: DEFAULT_MS } } });
    grouped = await spawnApp({ extra: { upstream: { timeout_ms: 60_000 } } });

    {
      const seed = new SeedClient(etcd, app.etcdPrefix);
      const pk = async (name: string, u: OpenAiUpstream) =>
        (
