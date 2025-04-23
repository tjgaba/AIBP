import { createHash } from "node:crypto";
import { createServer, type Server, type ServerResponse } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, pickFreePort, spawnApp, startOpenAiUpstream,
  waitConfigPropagation, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";
import { scrapeMetrics, sumMetric } from "../harness/metrics.js";

const KEY = "sk-latency-lifetime";
const E2E = "aibp_request_e2e_latency_seconds";
const TTFT = "aibp_request_ttft_seconds";
const contexts = [
  { endpoint: "chat/completions", provider: "openai", adapter: "openai" },
  { endpoint: "messages", provider: "anthropic", adapter: "anthropic" },
  { endpoint: "messages", provider: "deepseek", adapter: "openai" },
  { endpoint: "responses", provider: "openai", adapter: "openai" },
  { endpoint: "responses", provider: "deepseek", adapter: "openai" },
  { endpoint: "chat/completions", provider: "ensemble", adapter: "openai" },
];

describe("request latency labels survive buffering and configuration reloads", () => {
  let reachable = false;
  const apps: SpawnedApp[] = [];
  const upstreams: OpenAiUpstream[] = [];
  const servers: Server[] = [];
  beforeAll(async () => { reachable = await new EtcdClient().ping(); });
  afterAll(async () => {
    await Promise.all(apps.map((app) => app.exit()));
    await Promise.all(upstreams.map((upstream) => upstream.close()));
    await Promise.all(servers.map((server) => new Promise<void>((resolve, reject) => {
      server.closeAllConnections();
      server.close((error) => error ? reject(error) : resolve());
    })));
  });

  async function setup() {
    const app = await spawnApp({ extraEnv: {
      AIBP_OBSERVABILITY__METRICS__LABELS: JSON.stringify({
        ...Object.fromEntries([E2E, TTFT].map((metric) => [metric,
          ["endpoint", "model", "upstream_model", "status_class", "streaming", "api_key_id", "team_id", "user_id", "user_name"],
        ])),
      }),
    } });
    apps.push(app);
    return { app, seed: new SeedClient(new EtcdClient(), app.etcdPrefix) };
  }

  async function authorize(app: SpawnedApp, seed: SeedClient, models: string[]) {
    const apiKey = await seed.createApiKey({
      team_id: "original-team", user_id: "original-user", user_name: "Original User",
      key_hash: createHash("sha256").update(KEY).digest("hex"), allowed_models: models,
    });
    const client = new ProxyClient(app.proxyUrl, KEY);
    await waitConfigPropagation(async () => (await client.listModels()).status === 200);
    return { client, apiKey };
  }

  function request(app: SpawnedApp, endpoint: string, model: string) {
    return fetch(`${app.proxyUrl}/v1/${endpoint}`, {
      method: "POST", headers: { authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: JSON.stringify({ model, stream: true, max_tokens: 100,
        ...(endpoint === "responses" ? { input: "hello" } : { messages: [{ role: "user", content: "hello" }] }),
      }),
    });
  }

  test("buffered Responses keep streaming=true for both allowed and blocked output", async (ctx) => {
    if (!reachable) return ctx.skip();
