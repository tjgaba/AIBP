import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: routing failover. A "virtual" Model carries a Routing block
// with two targets — `fb-bad` (returns 502) and `fb-good` (returns
// 200). The default `failover` strategy starts at the first target;
// when `fb-bad` returns a retryable upstream error, dispatch falls
// back to `fb-good` and the caller never sees the failure.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for
// the request/response shape the caller sees.

const CALLER_PLAINTEXT = "sk-fb-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("fallback e2e: virtual routing fails over from 5xx to next target", () => {
  let app: SpawnedApp | undefined;
  let badUpstream: OpenAiUpstream | undefined;
  let goodUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    badUpstream = await startOpenAiUpstream({
      status: 502,
      errorBody: { error: { message: "upstream down", type: "server_error" } },
    });
    goodUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-good",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "fallback worked" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const badPk = await seed.createProviderKey({
      display_name: "fb-bad-pk",
      secret: "sk-mock",
      api_base: `${badUpstream.baseUrl}/v1`,
    });
    const goodPk = await seed.createProviderKey({
      display_name: "fb-good-pk",
      secret: "sk-mock",
      api_base: `${goodUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "fb-bad",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: badPk.id,
      // This test is specifically about retry-time failover (bad→good
      // within one request). Cooldown (post-PR #268) would mark fb-bad
      // after the readiness probe exercises the failover path, and
      // the subsequent test request would then skip fb-bad — defeating
      // the very contract the test is pinning. Disable cooldown here
      // so the test exercises only its target behavior.
      cooldown: { enabled: false },
    });
    await seed.createModel({
      display_name: "fb-good",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: goodPk.id,
    });
    // Virtual Model: routing-only. The schema is `oneOf` — a model
    // either carries a `routing` block (virtual router — no
    // provider/model_name/provider_key_id) or carries those three
    // (direct upstream — no routing). `failover` is the default
