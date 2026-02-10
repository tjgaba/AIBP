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

// E2E: OpenRouter `delta.reasoning` normalization on the *streaming*
// /v1/chat/completions path (#502, streaming parity with non-stream #648).
//
// OpenRouter (and some OpenAI-compatible aggregators) stream a reasoning
// model's chain-of-thought at `delta.reasoning`, NOT the DeepSeek-canonical
// `delta.reasoning_content`. The non-stream half (#648/#501) already
// normalizes `message.reasoning` → `reasoning_content`; before #502 the
// streaming delta type had no `reasoning` field, so with no per-key
// override an OpenRouter reasoning model dropped its whole reasoning trace
// on the streaming path. We assert the gateway surfaces it in the canonical
// `delta.reasoning_content` slot with no operator configuration.
//
// References:
// - Issue: api7/ai-gateway#502 (follow-up to #501 / api7/AIBP-Cloud#648)

const CALLER_PLAINTEXT = "sk-or-stream-reasoning-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const REASONING_A = "Let me think. ";
const REASONING_B = "6 * 7 = 42.";
const FINAL_ANSWER = "The answer is 42.";

function chunk(delta: Record<string, unknown>, finish: string | null = null) {
  return JSON.stringify({
    id: "cmpl-or-stream",
    object: "chat.completion.chunk",
    created: 1,
    model: "openrouter/some-reasoner",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
}

describe("openrouter delta.reasoning normalization on streaming /v1/chat/completions (#502)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
