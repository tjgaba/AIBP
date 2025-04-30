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

// E2E: /v1/messages cross-provider content-block translation (#722,
// AIBP-Cloud#873 §⑤ "Anthropic Messages 跨厂商 仅文本块").
//
// Pre-#722 the inbound parse dropped every non-text block silently, so a
// Claude-Code-style multi-turn tool loop pointed at a non-Anthropic
// Model lost its tool history (the upstream saw empty user turns), and
// vision inputs vanished. These cases pin the translated UPSTREAM wire
// (what the OpenAI-compatible provider actually receives) for the two
// journeys that matter:
//
//   1. Multi-turn tool loop: assistant `tool_use` history →
//      `tool_calls[]`; user `tool_result` → a `role:"tool"` message
//      that directly follows the assistant tool_calls turn (OpenAI
//      ordering requirement); trailing user text survives.
//   2. Vision: user `image` (base64) block → `image_url` data-URL part
//      alongside the text part.

const CALLER_PLAINTEXT = "sk-blocks-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("anthropic content blocks → OpenAI upstream (#722)", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  async function modelBackedBy(name: string) {
    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-blocks",
        object: "chat.completion",
        model: "gpt-4o",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "done" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 },
      },
    });
    upstreams.push(upstream);
    const pk = await seed!.createProviderKey({
      display_name: `${name}-pk`,
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed!.createModel({
      display_name: name,
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: pk.id,
    });
    // Gate on the DP snapshot, not the store: /v1/models only lists the
    // model once the snapshot has it, and only authenticates once the
    // caller key has propagated too. Touches no upstream.
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      if (res.status !== 200) return false;
      const body = (await res.json()) as { data?: Array<{ id?: string }> };
      return (body.data ?? []).some((m) => m.id === name);
    });
    return upstream;
  }

  test("multi-turn tool loop history reaches the OpenAI upstream intact", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }
    const upstream = await modelBackedBy("blocks-tools-model");

    const resp = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": CALLER_PLAINTEXT,
        "anthropic-version": "2023-06-01",
      },
