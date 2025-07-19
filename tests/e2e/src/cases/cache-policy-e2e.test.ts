import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: prompt-response cache policy, identical-request short-circuit.
// With a `CachePolicy{applies_to: "all", enabled: true}` in scope, two
// identical chat completions must result in the upstream being hit only
// once — the second response is served from cache. The gateway emits
// a public `x-aibp-cache: hit|miss` response header (per
// `docs/api-proxy.md` §3 — `hit` if served from cache, `miss`
// otherwise; absent for streaming responses and absent when no
// enabled cache_policy applies to the request). The header is
// observed by cp-api and the dashboard's /logs view via the
// telemetry path; both the header and the persisted
// `usage_events.cache_status` field expose the cache outcome.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for
// the request/response shape.

const CALLER_PLAINTEXT = "sk-cache-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("cache policy e2e: identical request hits cache", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "cache-e2e-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "cache-e2e",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    // A policy requires `name`, `enabled`, and `applies_to` to take
    // effect.
    await seed.createCachePolicy({
      name: "cache-e2e-policy",
      enabled: true,
      applies_to: "all",
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["cache-e2e"],
