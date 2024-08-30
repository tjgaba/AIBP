import { createHash, randomUUID } from "node:crypto";
import { connect } from "node:net";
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

// E2E: per-policy cache backend dispatch (api7/AIBP-Cloud#519 B.8).
//
// `CachePolicy.backend` selects which cache instance serves a request:
// - `memory` → the in-process cache, always available;
// - `redis`  → the shared redis cache, available iff the bootstrap
//   config carries `cache.redis`.
//
// A `redis` policy on a memory-only DP must DISABLE caching for its
// matching requests — every identical call pays the upstream and no
// `x-aibp-cache` header is emitted. The pre-fix behavior silently
// fell back to the node-local memory cache, which would serve the
// second call from cache while the policy claims shared semantics.

const CALLER_PLAINTEXT = "sk-cache-backend-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const REDIS_URL =
  process.env.AIBP_E2E_REDIS ?? "redis://127.0.0.1:6379";

/** RESP-level PING so the redis-positive suite can skip honestly when
 *  no redis is reachable (CI provisions redis:7-alpine on :6379). */
async function redisPing(url: string): Promise<boolean> {
  const m = /^redis:\/\/(?:[^@/]*@)?([^:/]+)(?::(\d+))?/.exec(url);
  if (!m) return false;
  const host = m[1];
  const port = m[2] ? Number(m[2]) : 6379;
  return new Promise((resolve) => {
    const sock = connect({ host, port }, () => sock.write("PING\r\n"));
    const done = (ok: boolean) => {
      sock.destroy();
      resolve(ok);
    };
    sock.once("data", (buf) => done(buf.toString().startsWith("+PONG")));
    sock.once("error", () => done(false));
    sock.setTimeout(1000, () => done(false));
  });
}

interface SeededApp {
  app: SpawnedApp;
}

/**
 * Seed one DP with:
 * - a model `<modelAlias>` plus a `redis`-backend policy scoped to it
 *   (the subject under test), and
 * - a canary model `<canaryAlias>` plus a `memory`-backend policy
 *   scoped to it, created AFTER the redis policy.
 *
 * etcd delivers watch events in revision order, so once the canary
 * policy is observable (its responses carry `x-aibp-cache`), the
 * earlier redis policy is in the snapshot too. Without that positive
 * signal, the "no caching happened" assertions below could pass
 * vacuously while the policy simply hadn't propagated yet.
 */
async function seedApp(
  app: SpawnedApp,
  upstreamBase: string,
  modelAlias: string,
  canaryAlias: string,
): Promise<SeededApp> {
  const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
  const pk = await seed.createProviderKey({
    display_name: `${modelAlias}-pk`,
    secret: "sk-mock",
    api_base: `${upstreamBase}/v1`,
  });
  for (const alias of [modelAlias, canaryAlias]) {
    await seed.createModel({
      display_name: alias,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
