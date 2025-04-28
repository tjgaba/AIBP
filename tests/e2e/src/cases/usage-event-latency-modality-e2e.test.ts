import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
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
import { startMockOtlp, type CapturedSpan, type MockOtlp } from "../harness/otlp-mock.js";

// E2E for ticket-analysis#1051, items 2–5, read off real exports of a real
// `aibp` binary:
//
// - `api_key_name`: the authenticating key's display name on every event,
//   whatever the content mode.
// - `gateway_overhead_ms`: on the request's terminal event, the caller's
//   wait (`downstream_latency_ms`) minus the time spent waiting on an
//   upstream — every failed attempt whole, the winner up to its first
//   streamed frame or its whole answer when buffered.
// - `upstream_tpot_ms`: per streamed, successful attempt,
//   `(upstream_latency_ms - upstream_ttft_ms) / (output tokens - 1)`.
// - audio / image token counts as the upstream reported them.

const CALLER = "sk-latency-modality";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const KEY_NAME = "team-a-batch-key";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "latency-modality";

const FIRST_TRY_MS = 400;
const SECOND_TRY_MS = 300;
const FIRST_FRAME_MS = 400;
const FRAME_GAP_MS = 80;

function chunk(delta: Record<string, unknown>, extra: Record<string, unknown> = {}): string {
  return JSON.stringify({
    id: "chatcmpl-lm",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: null }],
    ...extra,
  });
}

const STREAM = [
  chunk({ role: "assistant", content: "a" }),
  chunk({ content: "b" }),
  chunk({ content: "c" }),
  chunk({ content: "d" }),
  chunk({ content: "e" }),
  JSON.stringify({
    id: "chatcmpl-lm",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [],
    usage: { prompt_tokens: 7, completion_tokens: 5, total_tokens: 12 },
  }),
  "[DONE]",
];

const AUDIO_BODY = {
  id: "chatcmpl-audio",
  object: "chat.completion",
  model: "gpt-4o-audio-preview",
  choices: [{ index: 0, message: { role: "assistant", content: "heard you" }, finish_reason: "stop" }],
