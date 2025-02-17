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

// AIBP-Cloud#1234: `aibp_proxy_requests_total` / `aibp_llm_requests_total`
// and their duration histograms were emitted by the chat and messages
// handlers ONLY. Every other endpoint recorded just the legacy
// `aibp_requests_total`, so `/v1/responses` traffic (Codex and friends) was
// missing from every request-count and success-rate query built on the
// detailed families — while still appearing in the legacy one, which made
// the gap look like a query mistake rather than absent instrumentation.
//
// These specs pin the two halves of the fix: the inference endpoints reach
// the LLM families, and the non-inference proxy surfaces reach the proxy
// families WITHOUT being counted as LLM requests.

const CALLER_PLAINTEXT = "sk-request-metrics-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const MODEL = "reqmetrics-gpt";
const PT_ROUTE = "reqmetrics-ptr";
const PT_PREFIX = "/passthrough/reqmetrics";

describe("request metrics endpoint coverage e2e", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({ nonStreamBody: responsesBody() });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: `${MODEL}-pk`,
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createPassthroughRoute({
      name: PT_ROUTE,
      path_prefix: PT_PREFIX,
      target_url: `${upstream.baseUrl}/v1`,
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [MODEL],
      allowed_routes: [PT_ROUTE],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

