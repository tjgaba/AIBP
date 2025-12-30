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

// least_busy on the passthrough endpoints. The in-flight counter used
// to be fed by /v1/chat/completions only: /v1/messages and
// /v1/responses dispatched without ever raising it, so a least_busy
// group serving Anthropic-SDK or Codex traffic saw all-zero counts and
// silently degraded to declaration order (failover) — same
// silent-degradation class as AIBP-Cloud#954. These tests mirror
// least-busy-routing-e2e.test.ts (chat) for both endpoints: occupy the
// declared-first slow target with an un-awaited request, then assert
// the next request diverts to the idle one.

const CALLER_PLAINTEXT = "sk-least-busy-passthrough-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function chatBody(content: string) {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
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

function responsesShapeBody(text: string) {
  return {
    id: `resp_${text}`,
    object: "response",
    created_at: Math.floor(Date.now() / 1000),
    status: "completed",
    model: "gpt-4o-mini",
    output: [
      {
        id: `msg_${text}`,
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text }],
      },
    ],
    usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
  };
}

describe("least-busy routing via passthrough endpoints e2e", () => {
  let app: SpawnedApp | undefined;
