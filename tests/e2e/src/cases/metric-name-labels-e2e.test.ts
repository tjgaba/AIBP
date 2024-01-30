import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom, EtcdClient, ProxyClient, SeedClient, spawnApp, startOpenAiUpstream,
  waitConfigPropagation, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";
import { metricDelta, scrapeMetrics } from "../harness/metrics.js";

// A Prometheus user who slices by team or API key should read who it is
// from the scrape, not by mapping ids through the Admin API. Every id label
// therefore has a name label beside it that `observability.metrics.labels`
// can select, resolved from the named resource's own document: `teams` and
// `users` documents for the key's team and member, the key's own
// `display_name`, the ProviderKey's, the rate-limit policy's.

const hash = (s: string) => createHash("sha256").update(s).digest("hex");
const MODEL = "name-labels-model";
const NAMED_KEY = "sk-name-labels-named";
const BARE_KEY = "sk-name-labels-bare";
const POLICY_KEY = "sk-name-labels-policy";
const INLINE_KEY = "sk-name-labels-inline";
const CALLER = ["api_key_id", "api_key_name", "team_id", "team_name", "user_id", "user_name"];
const NAME_LABELS = ["api_key_name", "team_name", "policy_name"];

function chat(app: SpawnedApp, key: string) {
  return new ProxyClient(app.proxyUrl, key).chat({
    model: MODEL, messages: [{ role: "user", content: "hi" }],
  });
}

async function scrapeText(app: SpawnedApp): Promise<string> {
  const res = await fetch(`${app.metricsUrl}/metrics`);
  expect(res.ok).toBe(true);
  return res.text();
}

describe("metric name labels resolve from the named documents", () => {
  let reachable = false;
  let upstream: OpenAiUpstream | undefined;
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  const teamId = randomUUID();
  const userId = randomUUID();
  let pkId = "";
  let policyId = "";
  let named: { id: string; value: Record<string, unknown> } | undefined;
  let bareId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    reachable = await etcd.ping();
    if (!reachable) return;
    upstream = await startOpenAiUpstream();
    app = await spawnApp({ extraEnv: {
      AIBP_OBSERVABILITY__METRICS__LABELS: JSON.stringify({
        aibp_proxy_requests_total: ["endpoint", ...CALLER],
        aibp_llm_input_tokens_total: CALLER,
        aibp_deployment_requests_total: ["model", "provider_key_id", "provider_key_name"],
        aibp_ratelimit_rejections_total: ["layer", "policy_id", "policy_name"],
        aibp_ratelimit_remaining_requests: ["api_key_id", "api_key_name", "model"],
      }),
    } });
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.update("teams", teamId, { name: "Platform" });
    await seed.update("users", userId, { name: "Alice From Users" });
    const pk = await seed.createProviderKey({
      display_name: "Primary OpenAI", secret: "sk-mock", api_base: `${upstream.baseUrl}/v1`,
    });
    pkId = pk.id;
    await seed.createModel({
      display_name: MODEL, provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id,
    });
    // Its `user_name` is deliberately not the users document's name: the
    // document is the member's current name and wins.
    named = await seed.createApiKey({
      key_hash: hash(NAMED_KEY), allowed_models: [MODEL], display_name: "Billing key",
