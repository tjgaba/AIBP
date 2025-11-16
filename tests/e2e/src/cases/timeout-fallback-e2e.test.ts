import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E for #554: timeout-triggered fallback.
//
// A "virtual" routing Model fails over to its next target not only on an
// upstream error / 5xx (covered by fallback-e2e) but also when the primary
// is too SLOW:
//   - non-streaming `timeout` — the whole upstream call must finish in time;
//   - streaming `stream_timeout` — each chunk (the first one and every
//     inter-chunk gap) must arrive in time. A first-chunk timeout fails
//     over before any bytes reach the client; a mid-stream stall terminates
//     the stream like any other upstream error (no fallback once committed).
//
// Exercises the `timeout` + `stream_timeout` knobs. Reference: OpenAI
// Chat Completions spec for the request/response shape.

const CALLER_PLAINTEXT = "sk-timeout-fb-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const SLOW_MS = 3000;
const TIMEOUT_MS = 300;
const GENEROUS_MS = 10_000;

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

function finish(): string {
  return JSON.stringify({
    id: "evt",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
  });
}

function streamFor(content: string): string[] {
  return [chunk(content), finish(), "[DONE]"];
}

describe("timeout fallback e2e (#554)", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  // Non-streaming upstreams.
  let nsSlow: OpenAiUpstream | undefined;
  let nsFast: OpenAiUpstream | undefined;
  let nsBackup: OpenAiUpstream | undefined;
  // Streaming upstreams.
  let stSlow: OpenAiUpstream | undefined;
  let stFast: OpenAiUpstream | undefined;
  let stStall: OpenAiUpstream | undefined;
  let stBackup: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
