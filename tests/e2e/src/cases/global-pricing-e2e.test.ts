import { createHash } from "node:crypto";
import OpenAI from "openai";
import { WebSocketServer, type WebSocket as WsSocket } from "ws";
import { WebSocket } from "undici";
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

// E2E: shared pricing documents (AIBP-Cloud#1546) against a real `aibp`
// binary, a real etcd and mock upstreams.
//
// A model can take its per-token price from a `pricing` document instead
// of carrying `cost` inline. The gateway watches two prefixes for these:
// its own environment's, and the shared `<base>/global/` catalog. What
// the cases below pin is the resolution order and its consequences —
// environment over global over inline, a price edit taking effect with no
// model document rewritten, the catalog carrying nothing but prices, and
// the same chain pricing the usage events.

const CALLER_PLAINTEXT = "sk-global-pricing-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

function okBody(content: string) {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "gpt-4o-mini",
    choices: [
      { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

describe("global pricing e2e: pricing documents drive least_cost", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let global: SeedClient | undefined;
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    // The shared catalog: `<base>/global/`, the one collection the
    // gateway reads from outside its own environment prefix.
    global = new SeedClient(etcd, `${app.etcdPrefix}/global`);
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  async function createOpenAiModel(
    displayName: string,
    upstream: OpenAiUpstream,
    extra: Record<string, unknown> = {},
  ): Promise<{ id: string }> {
    if (!seed) throw new Error("seed client not initialized");
    const providerKey = await seed.createProviderKey({
      display_name: `${displayName}-pk`,
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    return seed.createModel({
      display_name: displayName,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: providerKey.id,
      ...extra,
    });
  }

  function client(): OpenAI {
    return new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app?.proxyUrl}/v1`,
      maxRetries: 0,
    });
  }

  /** Upstream-neutral readiness: `/v1/models` lists the named rows. */
  async function waitForModels(...names: string[]): Promise<void> {
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      if (res.status !== 200) return false;
      const ids =
        ((await res.json()) as { data?: Array<{ id?: string }> }).data?.map((m) => m.id) ?? [];
      return names.every((n) => ids.includes(n));
    });
  }

  /**
