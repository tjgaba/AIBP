import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-prometheus-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("prometheus metrics e2e", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: responseBody(),
    });
    // Held-back: the "admin listener does not serve /metrics" test fetches
    // `${app.adminUrl}/metrics` and expects 404, which needs the admin
    // listener bound (unbound → connection refused, never a 404). The suite
    // default is now admin-off, so this test opts back in.
    app = await spawnApp({ admin: true });
    seed = new SeedClient(etcd, app.etcdPrefix);

    await configureOpenAi(seed, upstream, "prometheus-gpt");
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("scrape contains AIBP-native request and token metrics", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    const proxy = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    await waitConfigPropagation(async () => {
      const probe = await proxy.chat({
        model: "prometheus-gpt",
        messages: [{ role: "user", content: "ready" }],
      });
      return probe.status === 200;
    });

    const { status, body } = await proxy.chat({
      model: "prometheus-gpt",
      messages: [{ role: "user", content: "metrics" }],
    });
    expect(status, JSON.stringify(body)).toBe(200);

    const scrape = await fetch(`${app.metricsUrl}/metrics`);
    expect(scrape.status).toBe(200);
    const text = await scrape.text();

    expect(text).toContain("aibp_proxy_requests_total");
    expect(text).toContain("aibp_llm_requests_total");
    expect(text).toContain("aibp_llm_input_tokens_total");
    expect(text).toContain("aibp_llm_output_tokens_total");
    expect(text).toContain("aibp_llm_total_tokens_total");
    expect(text).toContain("aibp_proxy_in_flight_requests");
    expect(text).toMatch(
      /aibp_proxy_requests_total\{[^}]*endpoint="\/v1\/chat\/completions"[^}]*model="prometheus-gpt"[^}]*status="200"/,
    );
