import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for #911 finding [21]: the non-chat proxy endpoints reserved the
// rate-limit layers but never committed the actual token cost, so their TPM/
// TPD (token-per-minute/day) counters never moved — a caller could bypass
// token-rate limits by routing traffic through them. This exercises the fix
// on /v1/completions: with a TPM cap of 10 and an upstream that reports 16
// tokens, the first call must succeed (and commit its 16 tokens) and the
// second must be rejected 429. Pre-fix the counter stayed 0 and the second
// call also succeeded.

const CALLER_PLAINTEXT = "sk-tpm-commit-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const TPM = 10;
// Upstream-reported usage per call: 8 + 8 = 16 > TPM, so ONE call exhausts it.
const COMPLETION_BODY = {
  id: "cmpl-mock",
  object: "text_completion",
  created: 0,
  model: "gpt-3.5-turbo-instruct",
  choices: [{ text: "hello", index: 0, finish_reason: "stop", logprobs: null }],
  usage: { prompt_tokens: 8, completion_tokens: 8, total_tokens: 16 },
};

// #950 boundary, at the layer a caller sees it: an upstream that reports
// usage landing EXACTLY on the cap must exhaust the budget, not leave one
// more request's worth of it. Post-paid token accounting already lets the
// crossing request through; admitting a further one on top of that is the
// avoidable overshoot.
const EXACT_TPM = 10;
const EXACT_BODY = {
  id: "cmpl-exact",
  object: "text_completion",
  created: 0,
  model: "gpt-3.5-turbo-instruct",
  choices: [{ text: "hello", index: 0, finish_reason: "stop", logprobs: null }],
  usage: { prompt_tokens: 5, completion_tokens: 5, total_tokens: 10 },
};

describe("completions TPM boundary: usage exactly on the cap (#950)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;
  const caller = "sk-tpm-exact-caller";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({ nonStreamBody: EXACT_BODY });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "tpm-exact-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "tpm-exact",
