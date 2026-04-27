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

// E2E: a non-streaming cache HIT must still run output guardrails (#448).
// Pre-fix, cache hits returned the stored body without any output check,
// so a response cached before an output guardrail existed (or under a key
// without one) could be replayed past a guardrail that should block it.
//
// The mock upstream's canned reply is "mock reply"; we attach an output
// guardrail blocking the literal "reply" AFTER the response is cached,
// then re-issue the identical (cached) request and require it to be
// blocked rather than served from cache.

const CALLER = "sk-cache-gr-caller";
const HASH = createHash("sha256").update(CALLER).digest("hex");
const CACHED_PROMPT = "cache-and-guard-me";

describe("cache hit runs output guardrails (#448)", () => {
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
      display_name: "cache-gr-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "cache-gr",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createCachePolicy({
      name: "cache-gr-policy",
      enabled: true,
      applies_to: "all",
    });
    await seed.createApiKey({ key_hash: HASH, allowed_models: ["cache-gr"] });
    const proxy = new ProxyClient(app.proxyUrl, CALLER);
