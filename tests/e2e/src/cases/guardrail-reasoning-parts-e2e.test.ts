import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an assistant turn's replayed reasoning can arrive as a content part
// instead of the `reasoning_content` field — Mistral's
// `{type:"thinking", thinking:[{type:"text", text}], signature?}`,
// Databricks' `{type:"reasoning", summary:[{type:"summary_text", text,
// signature?}]}`, and the Anthropic-shaped `{type:"thinking",
// thinking:"<text>", signature?}`. Input guardrails must treat it exactly as they treat
// `reasoning_content`:
//
//   - a block rule fires on text in either part, signed or not;
//   - a mask rule rewrites an unsigned part before dispatch, and forwards a
//     signed one byte-identical (rewriting signed reasoning would break the
//     signature the upstream verifies);
//   - a passthrough route scans both parts too.

const CALLER = "sk-reasoning-parts-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const MODEL = "reasoning-parts-model";
const BLOCKWORD = "reasoningpartforbidden";
const LATEST_TURN_BLOCKWORD = "latestturnreasoningforbidden";
const SEGMENT_BLOCKWORD = "segmentreasoningforbidden";
const EMAIL = "carol@example.com";
const MASKED = "[EMAIL_REDACTED]";

const mistralPart = (text: string, signature?: string) => ({
  type: "thinking",
  thinking: [{ type: "text", text }],
  ...(signature === undefined ? {} : { signature }),
});

const anthropicPart = (thinking: string, signature?: string) => ({
  type: "thinking",
  thinking,
  ...(signature === undefined ? {} : { signature }),
});

const databricksPart = (...entries: Array<{ text: string; signature: string }>) => ({
  type: "reasoning",
  summary: entries.map((e) => ({ type: "summary_text", ...e })),
});

const historyWith = (parts: unknown[]) => [
  { role: "user", content: "What is the weather in Paris?" },
  { role: "assistant", content: [...parts, { type: "text", text: "Let me check." }] },
  { role: "user", content: "Go on." },
];

describe("input guardrails read replayed reasoning content parts", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let proxy: ProxyClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "reasoning-parts-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createPassthroughRoute({
      name: "reasoning-parts-tunnel",
      path_prefix: "/reasoning-parts",
      target_url: `${upstream.baseUrl}/v1`,
      provider_key_id: pk.id,
    });
