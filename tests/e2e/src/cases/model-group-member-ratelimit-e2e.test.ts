import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  metricDelta,
  scrapeMetrics,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#1087: a Model Group dispatch must honor each
// TARGET's own `rate_limit`, not just the group entry's. Pre-fix the
// pre-dispatch reservation covered only the requested entry (the group,
// which carries no limits), so a member's RPM/TPM was silently ignored
// and every request kept landing on the over-limit first target.
//
// Post-fix each routing attempt reserves the target's model-scoped
// layers first (mirroring the ensemble per-sub-call reservation, #620):
// an over-limit member becomes a failed 429 attempt that fails over to
// the next target — LiteLLM's semantics, where rate-limited deployments
// are filtered from the candidate set — and a request served by a
// member commits its token cost to that member's TPM bucket.

const CALLER_PLAINTEXT = "sk-1087-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
// Readiness-probe caller allowed to access NOTHING: a chat call with it
// returns 404 while a name is absent from the snapshot and 403 once it
// propagated. The 403 fires at the ACL gate, before any rate-limit
// reservation, so probing never consumes the member quotas under test
// (and this key is allowed nothing, so its /v1/models listing is always
// empty and can't be the probe).
const PROBE_PLAINTEXT = "sk-1087-probe";
const PROBE_KEY_HASH = createHash("sha256")
  .update(PROBE_PLAINTEXT)
  .digest("hex");

function chatBody(content: string) {
  return {
    id: "cmpl-1087",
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
    usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
  };
}

function chunk(json: Record<string, unknown>): string {
  return JSON.stringify({
    id: "chatcmpl-1087",
    object: "chat.completion.chunk",
    created: 0,
    model: "gpt-4o-mini",
    ...json,
  });
}

function streamEvents(content: string, totalTokens: number): string[] {
  return [
    chunk({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] }),
    chunk({ choices: [{ index: 0, delta: { content }, finish_reason: null }] }),
    chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
    chunk({
      choices: [],
      usage: {
        prompt_tokens: totalTokens - 2,
        completion_tokens: 2,
        total_tokens: totalTokens,
      },
    }),
    "[DONE]",
  ];
}

function anthropicMessageBody(text: string) {
  return {
    id: `msg_${text}`,
    type: "message",
    role: "assistant",
    content: [{ type: "text", text }],
    model: "claude-3-5-haiku-20241022",
    stop_reason: "end_turn",
    usage: { input_tokens: 5, output_tokens: 4 },
  };
}

type ChatResult = {
  status: number;
  body: {
    choices?: Array<{ message?: { content?: string } }>;
    error?: { message?: string };
  };
};

describe("model group member rate limit e2e (AIBP-Cloud#1087)", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let proxy: ProxyClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

