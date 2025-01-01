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
import { startMockOtlp, type CapturedSpan, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: an exported span names the model entry the caller addressed by id
// (`aibp.requested_model_id`) beside the entry that served the attempt
// (`aibp.model_id`), so a trace backend can join a routing group's traffic
// across a rename of the group.
//
// - A routing-group request: every attempt span — the failed primary and the
//   fallback that served — carries the GROUP's id, while `aibp.model_id`
//   names that attempt's own target. Covered non-streamed and streamed.
// - A direct-model request: both attributes carry the model's own id.

const CALLER = "sk-otlp-requested-model-id-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const GROUP = "rmid-group";
const PRIMARY = "rmid-primary";
const SECONDARY = "rmid-secondary";
const STREAM_GROUP = "rmid-stream-group";
const STREAM_TARGET = "rmid-stream-target";
const DIRECT = "rmid-direct";

const KIND_SERVER = 2;

const OK_BODY = {
  id: "chatcmpl-rmid",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
};

function streamChunk(json: Record<string, unknown>): string {
  return JSON.stringify({
    id: "chatcmpl-rmid-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    ...json,
  });
}

const STREAM_EVENTS = [
  streamChunk({ choices: [{ index: 0, delta: { role: "assistant", content: "hi" }, finish_reason: null }] }),
  streamChunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
  streamChunk({ choices: [], usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 } }),
  "[DONE]",
];

async function waitFor<T>(what: string, probe: () => T | undefined, timeoutMs = 15_000): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
