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

// E2E: routing failover edge cases. The existing fallback-e2e covers
// the happy path (5xx → fallback → 200). Two real user pain points
// that prior coverage didn't pin:
//
//   1. Non-retryable client errors (400 bad request) MUST NOT trigger
//      fallback. The caller's bug should surface immediately, not get
//      silently re-routed to a different upstream that might 200 on a
//      different prompt — that would mask request bugs and is a real
//      production debugging trap.
//
//   2. When all targets fail, the caller must see a clean error
//      envelope. Hangs or generic 500s break SDK error-handling
//      assumptions.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for
// the request/response shape; the gateway's fallback policy is its
// own contract.

const CALLER_PLAINTEXT = "sk-fb-edges-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("fallback edge cases e2e", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  // Each test sets up its own pair/triple of mock upstreams so the
  // request-count assertions stay isolated across cases.
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Wildcard ApiKey lets the same caller reach every per-test
    // virtual model without re-issuing keys.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test("non-retryable 4xx (400) does NOT trigger fallback — caller sees the 4xx", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    // First target returns a 400 with an OpenAI-shape error envelope.
    // The point of fallback is to insulate callers from upstream
    // *infrastructure* failures (timeouts, 5xx, connection resets) —
    // not from the caller's own bad input. A 400 means "your request
    // is malformed"; falling over to a different upstream and getting
    // a 200 there would tell the caller "you know what, try again, it
    // worked the second time" — which is misleading.
    const badRequestUpstream = await startOpenAiUpstream({
      status: 400,
      errorBody: {
        error: {
          message: "Invalid 'model' parameter",
          type: "invalid_request_error",
          code: "invalid_model",
        },
      },
    });
    const goodUpstream = await startOpenAiUpstream({
