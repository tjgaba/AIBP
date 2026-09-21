import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: a DIRECT model — one with no model group — has a retry budget.
//
// The budget used to live only on `routing`, so a model that was not behind
// a group got zero retries and there was no field to change that: a single
// 502 went straight back to the caller. `Model.retries` now carries it,
// defaulting to the deployment-wide `upstream.retries` (2), so the direct
// path behaves like the group path.
//
// Every case drives an always-503 upstream and asserts the ATTEMPT COUNT,
// which is exact and non-flaky (unlike timing). Three properties are pinned:
//   1. the default budget retries a direct model (3 attempts, not 1),
//   2. `retries: 0` on the model is a real opt-out (1 attempt), and
//   3. the budget reaches endpoints that never had a retry loop at all —
//      `/v1/embeddings` stands in for the seven single-model endpoints.

const CALLER_PLAINTEXT = "sk-direct-retries-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** initial + 2 retries, from the built-in `upstream.retries` default. */
const EXPECTED_DEFAULT_ATTEMPTS = 3;

describe("direct model retries e2e: a model outside a group has a retry budget", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Every request returns a retryable 503, so the attempt count is exactly
    // the budget the gateway applied.
    upstream = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: { message: "always down", type: "server_error" } },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "direct-retries-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });

    // Direct model: no `routing` block, no explicit `retries` → inherits the
    // deployment default. This is the configuration that used to be pinned
