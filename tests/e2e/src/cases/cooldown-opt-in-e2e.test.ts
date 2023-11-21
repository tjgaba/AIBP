import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForLogLines,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

/**
 * Two contracts that live next to each other (AIBP-Cloud#1499).
 *
 * 1. **Cooldown is opt-in.** A direct model whose operator never wrote a
 *    `cooldown` block is never taken out of rotation, however the
 *    upstream fails. It used to be the opposite: an absent block became
 *    a default one that read as enabled, so every such model cooled for
 *    30s on a built-in status list — 401/408/429/500/502/503/504 — while
 *    the console showed cooldown as disabled.
 * 2. **An exclusion is on the record.** When cooldown IS enabled and the
 *    filter drops the cooling target before the dispatch loop starts,
 *    the gateway says so, naming the target and the reason, at a level a
 *    production deployment is already running at. Without it the request
 *    that never tried the target and the group that only ever had one
 *    candidate leave the same trace.
 */

const CALLER_PLAINTEXT = "sk-cooldown-opt-in-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function okBody(content: string) {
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

describe("cooldown is opt-in — an unconfigured model stays in rotation", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let failing: OpenAiUpstream | undefined;
  let stable: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // 503 is in the trigger list the gateway used to apply on its own.
    failing = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: { message: "upstream down", type: "server_error" } },
    });
    stable = await startOpenAiUpstream({ nonStreamBody: okBody("stable-served") });

    app = await spawnApp({ admin: false });
    admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    seed = new SeedClient(etcd, app.etcdPrefix);

    const failPk = await seed.createProviderKey({
      display_name: "optin-fail-pk",
      secret: "sk-mock",
      api_base: `${failing.baseUrl}/v1`,
    });
    const stablePk = await seed.createProviderKey({
      display_name: "optin-stable-pk",
      secret: "sk-mock",
      api_base: `${stable.baseUrl}/v1`,
    });

    // No `cooldown` block anywhere — exactly what the control plane
    // projects for an operator who left cooldown switched off.
    await seed.createModel({
      display_name: "optin-primary",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: failPk.id,
    });
    await seed.createModel({
      display_name: "optin-stable",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: stablePk.id,
    });
    await seed.createModel({
      display_name: "optin-router",
      routing: {
        strategy: "failover",
        targets: [{ model: "optin-primary" }, { model: "optin-stable" }],
        max_fallbacks: 1,
      },
    });
    // Seeded last: the key authenticating is the gate that implies every
    // resource above is in the snapshot.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["optin-router"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await failing?.close();
    await stable?.close();
  });

  test("a 503 on a model with no cooldown config leaves it in the candidate list", async (ctx) => {
