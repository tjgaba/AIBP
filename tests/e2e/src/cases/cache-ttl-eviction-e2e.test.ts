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

// E2E: cache TTL expiry.
//
// CachePolicy carries a `ttl_seconds` field — defined in
// `crates/aibp-core/src/models/cache_policy.rs` and accepted by
// the admin API at `/admin/v1/cache_policies`. (CachePolicy CRUD
// is not yet covered in `docs/api-admin.md`; tracked as a doc-gap
// follow-up.) When `ttl_seconds` is set, an entry stored under
// that policy must be returned from cache only while it is
// younger than `ttl_seconds`. After expiry the gateway must miss
// and re-dispatch upstream.
//
// One contract pinned here:
//
//   - With `ttl_seconds: 2`, an entry stored at t=0 returns
//     `x-aibp-cache: hit` at t=1 and `x-aibp-cache: miss` at
//     t=4 (the upstream is re-hit on the post-expiry call).
//
// Why this matters: TTL is the only mechanism the operator has
// for time-bounded staleness — a regression that ignored
// `ttl_seconds` (always fell back to the cache backend's global
// TTL) would silently let stale answers serve indefinitely.
//
// Reference: `docs/api-admin.md` §4.5 (CachePolicy schema) and
// `docs/api-proxy.md` §3 (`x-aibp-cache` response header).

const CALLER_PLAINTEXT = "sk-cache-ttl-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const TTL_SECONDS = 2;
// Wall-clock buffer above TTL_SECONDS to keep the post-expiry probe
// stable across slow CI runners. Total in-test wait = ~TTL + buffer.
const POST_EXPIRY_WAIT_MS = (TTL_SECONDS + 2) * 1000;

describe("cache TTL eviction e2e: entry expires after ttl_seconds", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    // No admin listener: every resource here is seeded straight to etcd.
    app = await spawnApp({ exposeDebugHeaders: true, admin: false });
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "cache-ttl-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "cache-ttl-model",
      provider: "openai",
