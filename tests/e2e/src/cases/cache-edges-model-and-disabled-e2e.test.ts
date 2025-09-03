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

// E2E: cache edge cases not covered by cache-policy-e2e (#127 / #151
// C4.2 + C4.4):
//
//   1. Cache fingerprint includes the resolved model. Same prompt
//      against two distinct Models must NOT collide. The existing
//      fingerprint-collision case (PR #218) pins distinctness across
//      OpenAI-shape "extras" (`tools` / `seed` / `response_format`),
//      but never compared two different Models — a regression that
//      hashed only the prompt would have served a Model-A response
//      to a Model-B caller.
//
//   2. A scope covered ONLY by a `CachePolicy { enabled: false }`
//      sees no caching: every call re-hits the upstream and the
//      `x-aibp-cache` response header is absent. Per
//      `docs/api-proxy.md` §3 the header values are `hit` or
//      `miss` only — when no enabled policy applies (whether
//      because none exists or because the matching one is
//      disabled), the header is omitted entirely. A regression
//      that selected a disabled policy as the active one (and
//      then cached anyway) would either still emit the header or
//      still skip upstream on the second identical call; either
//      surfaces here.
//
// References:
//   - cache fingerprint contents: `docs/api-proxy.md` §4.2 (PR #191)
//   - CachePolicy schema: `crates/aibp-core/src/models/cache_policy.rs`
//     (doc section tracked in #201)

const CALLER_PLAINTEXT = "sk-cache-edges-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const SHARED_PROMPT = "cache-edges-shared-prompt";

describe("cache edges: model in fingerprint + enabled:false bypass", () => {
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

    // Two distinct Models pointing at the SAME mock upstream — only
    // the gateway-side `display_name` differs (and the upstream
    // `model_name` value the proxy rewrites to). If the cache
    // fingerprint correctly includes the model identifier, requests
    // against the two Models must be cached independently.
    const pk = await seed.createProviderKey({
      display_name: "cache-edges-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
