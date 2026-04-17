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

// E2E: the reasoning-effort knob survives cross-protocol translation in
// both directions (AIBP-Cloud#1474).
//
// Anthropic moved the control off `thinking.budget_tokens` and onto
// `output_config.effort`: the budget is deprecated on Opus 4.6 and
// rejected outright from 4.7, so a current client sends adaptive
// thinking plus an effort tier, or an effort tier alone. The gateway
// translated only `thinking`, so `output_config` fell into the
// drop-everything-else branch and the caller's tier never reached the
// upstream — an adaptive request arrived byte-identical whichever tier
// it asked for.
//
// These assert on what the mock upstream actually received, which is
// the only place the bug was visible: SLS `content_mode = full` records
// the client-side body from before translation, so an `output_config`
// there proves nothing about what went upstream.

const ANTHROPIC_IN_PLAINTEXT = "sk-effort-anthropic-in";
const ANTHROPIC_IN_KEY_HASH = createHash("sha256")
  .update(ANTHROPIC_IN_PLAINTEXT)
  .digest("hex");

describe("Anthropic Messages → OpenAI upstream: effort tier reaches the upstream (#1474)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-effort-01",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "hello" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
      },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "effort-xprov-pk",
      secret: "sk-openai-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "effort-xprov",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: ANTHROPIC_IN_KEY_HASH,
      allowed_models: ["effort-xprov"],
    });

    // The caller key is seeded last, so it authenticating implies the
    // whole seed set is in the snapshot. Gating on a `/v1/messages`
    // call instead would fail by timeout rather than by assertion when
    // the translation under test breaks.
    const proxy = new ProxyClient(app.proxyUrl, ANTHROPIC_IN_PLAINTEXT);
    await waitConfigPropagation(
      async () => (await proxy.listModels()).status === 200,
    );
  });

