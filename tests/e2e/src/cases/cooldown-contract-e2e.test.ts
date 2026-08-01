import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

/**
 * E2E contract tests for the post-#268 cooldown / filter behavior.
 *
 * These tests cover the audit findings from issue #264 that the
 * initial PR landed:
 *  - H1: 401 (auth failure) cools down even though it is non-retryable.
 *  - H2: Retry-After header from upstream drives the cooldown TTL.
 *  - H3: When every routing candidate is filtered out, the proxy
 *        fails fast with 503 + Retry-After (default policy).
 *  - H3 escape hatch: `when_all_unavailable: try_anyway` preserves the
 *        legacy "send to known-bad" behavior for operators that
 *        explicitly opt in.
 *  - M1: 429 cools down regardless of `retry_on_429` — cooldown and
 *        retry are independent layers.
 *
 * Every test exercises the real backend with mock upstreams (no
 * stubbing of the bridge or network layer) and asserts both client-
 * visible outcome and per-upstream request evidence.
 */

const CALLER_PLAINTEXT = "sk-cooldown-contract-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("cooldown contract (H1) — 401 cools down despite being non-retryable", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let authFailUpstream: OpenAiUpstream | undefined;
  let stableUpstream: OpenAiUpstream | undefined;
  let authFailModelID = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    authFailUpstream = await startOpenAiUpstream({
      status: 401,
      errorBody: {
        error: { message: "Incorrect API key provided", type: "invalid_request_error" },
      },
    });
    stableUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-h1-stable",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "h1 stable fallback" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });

    // Admin listener off; `admin` reads only /status/models on the metrics
    // listener, and every resource is seeded to etcd via `seed`.
    app = await spawnApp({ admin: false });
    admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    seed = new SeedClient(etcd, app.etcdPrefix);

    const failPk = await seed.createProviderKey({
      display_name: "h1-401-pk",
      secret: "sk-mock",
      api_base: `${authFailUpstream.baseUrl}/v1`,
    });
    const stablePk = await seed.createProviderKey({
      display_name: "h1-stable-pk",
      secret: "sk-mock",
      api_base: `${stableUpstream.baseUrl}/v1`,
    });

    authFailModelID = (
      await seed.createModel({
        display_name: "h1-401-model",
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: failPk.id,
        // Cooldown is opt-in — this suite's subject is what an
        // operator who enabled it gets.
        cooldown: { enabled: true },
      })
    ).id;
    await seed.createModel({
      display_name: "h1-stable-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: stablePk.id,
    });
    await seed.createModel({
      display_name: "h1-router",
      routing: {
        strategy: "failover",
        targets: [{ model: "h1-401-model" }, { model: "h1-stable-model" }],
        max_fallbacks: 1,
      },
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["h1-router", "h1-stable-model"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await authFailUpstream?.close();
    await stableUpstream?.close();
  });

  test("a 401 surfaces as 401 to the caller (non-retryable) AND cools down the target; next request skips the cooled target", async (ctx) => {
    if (!etcdReachable || !app || !admin || !authFailUpstream || !stableUpstream) {
      ctx.skip();
      return;
    }

    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });

    await waitConfigPropagation(async () => {
      try {
        const probe = await client.chat.completions.create({
          model: "h1-stable-model",
          messages: [{ role: "user", content: "ready-h1-stable" }],
        });
        return probe.choices[0]?.message.content === "h1 stable fallback";
      } catch {
        return false;
      }
    });

    // First request: 401 is non-retryable, so the dispatch loop
    // does NOT failover within this request — the 401 propagates
    // to the caller. This matches PR #263's retry semantics where
    // non-retryable 4xx stops the loop entirely. The new behavior
    // is purely that COOLDOWN is recorded anyway.
    let firstError: unknown;
    try {
      await client.chat.completions.create({
        model: "h1-router",
        messages: [{ role: "user", content: "trip 401 cooldown" }],
      });
    } catch (err) {
      firstError = err;
    }
    expect(firstError).toBeTruthy();
    expect((firstError as { status?: number }).status).toBe(401);
    expect(authFailUpstream.receivedRequests.length).toBeGreaterThanOrEqual(1);

    // The H1 contract: even though 401 is non-retryable, cooldown
    // was set on the failing target.
    const statuses = await admin.listModelStatuses();
    const failed = statuses.find((row) => row.id === authFailModelID)!;
    expect(failed.status).toBe("cooldown");
    expect(failed.status_reason).toBe("upstream_auth_failure");
    expect(failed.cooldown_until).toBeTruthy();

    // Second request: routing filter sees the 401 target is in
    // cooldown, picks the stable fallback as the first attempt.
    const failBaseline = authFailUpstream.receivedRequests.length;
    const stableBaseline = stableUpstream.receivedRequests.length;

    const second = await client.chat.completions.create({
      model: "h1-router",
      messages: [{ role: "user", content: "skip cooled-down 401 target" }],
    });
    expect(second.choices[0]?.message.content).toBe("h1 stable fallback");
    expect(authFailUpstream.receivedRequests.length - failBaseline).toBe(0);
    expect(stableUpstream.receivedRequests.length - stableBaseline).toBe(1);
  });
});

describe("cooldown contract (M1) — 429 cools down even when retry_on_429=false", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let rateLimitedUpstream: OpenAiUpstream | undefined;
  let stableUpstream: OpenAiUpstream | undefined;
  let rateLimitedModelID = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    rateLimitedUpstream = await startOpenAiUpstream({
      status: 429,
      errorBody: {
        error: { message: "Rate limit reached", type: "rate_limit_error" },
      },
    });
    stableUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-m1-stable",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "m1 stable fallback" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });

    // Admin listener off; `admin` reads only /status/models on the metrics
    // listener, and every resource is seeded to etcd via `seed`.
    app = await spawnApp({ admin: false });
    admin = new AdminClient(app.adminUrl, app.adminKey, app.metricsUrl);
    seed = new SeedClient(etcd, app.etcdPrefix);

    const rateLimitedPk = await seed.createProviderKey({
      display_name: "m1-429-pk",
      secret: "sk-mock",
      api_base: `${rateLimitedUpstream.baseUrl}/v1`,
    });
    const stablePk = await seed.createProviderKey({
      display_name: "m1-stable-pk",
      secret: "sk-mock",
      api_base: `${stableUpstream.baseUrl}/v1`,
    });

    rateLimitedModelID = (
      await seed.createModel({
        display_name: "m1-429-model",
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: rateLimitedPk.id,
        // Cooldown is opt-in — this suite's subject is what an
        // operator who enabled it gets.
        cooldown: { enabled: true },
      })
    ).id;
    await seed.createModel({
      display_name: "m1-stable-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: stablePk.id,
    });
    // Note: retry_on_429 defaults to false here. The pre-#268-fix
    // behavior would NOT cooldown a 429 in this configuration; the
    // M1 fix decouples cooldown from retry so the 429 must still
    // mark the target for backoff.
    await seed.createModel({
      display_name: "m1-router",
      routing: {
        strategy: "failover",
        targets: [{ model: "m1-429-model" }, { model: "m1-stable-model" }],
