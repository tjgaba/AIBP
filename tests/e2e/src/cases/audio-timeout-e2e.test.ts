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

// E2E for #911 finding [22]: the audio endpoints dispatched directly to the
// upstream WITHOUT applying the model's `timeout` (request_timeout) — the
// #554 per-model E2E timeout that every other non-streaming path already
// wires. A slow/blackholed audio provider could therefore pin a
// transcription request open past the model's configured deadline.
//
// Setup: an audio model whose provider upstream stalls for SLOW_MS before
// responding, with the model's `timeout` set to TIMEOUT_MS. The transcription
// request must be abandoned at ~TIMEOUT_MS. Before the fix it waited the full
// SLOW_MS (no timeout was applied); after, it fails fast.

const CALLER_PLAINTEXT = "sk-audio-timeout-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const SLOW_MS = 3000;
const TIMEOUT_MS = 400;

function chatReply(content: string): unknown {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: 0,
    model: "gpt-4o-mini",
    choices: [
      { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

describe("audio request timeout (#911 [22])", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let slow: OpenAiUpstream | undefined;
  let fast: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
