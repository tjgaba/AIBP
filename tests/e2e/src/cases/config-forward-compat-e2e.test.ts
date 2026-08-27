import { createHash, randomUUID } from "node:crypto";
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

// E2E for config forward compatibility (issue #871). Under the supported
// rolling-upgrade order the control plane upgrades first and may write
// resource documents carrying fields this data-plane version does not
// know. The observable contract:
//
// - such a document LOADS and behaves (an api_key authenticates real
//   traffic) with the unknown fields ignored — not whole-row rejected;
// - the tolerance is never silent: `GET /status/config` reports the
//   ignored fields as `partially_compatible[]` next to `rejected[]`,
//   and the metrics listener exposes a per-kind gauge;
// - a converged same-version deployment (documents written by this
//   version's own canonical shapes) reports ZERO partially-compatible
//   rows — the strictness that catches typos lives in the declarative
//   writers (`aibp validate`, the file source, the control plane).

const CALLER_PLAINTEXT = "sk-forward-compat-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

interface StatusConfig {
  state: string;
  applied?: { resource_counts: Record<string, number> };
  last_reload?: { successful: boolean; at: string };
  last_failure: { last_error_kind: string } | null;
  rejected: Array<{ resource_kind: string; resource_id: string }>;
  unknown_kinds: Array<{
    resource_kind: string;
    resource_id: string;
    last_error: string;
  }>;
  partially_compatible: Array<{
    resource_kind: string;
    field: string;
    count: number;
  }>;
}

async function getStatusConfig(app: SpawnedApp): Promise<StatusConfig> {
  const res = await fetch(`${app.metricsUrl}/status/config`);
  expect(res.status).toBe(200);
  return (await res.json()) as StatusConfig;
}

async function scrape(app: SpawnedApp): Promise<string> {
  const res = await fetch(`${app.metricsUrl}/metrics`);
  expect(res.status).toBe(200);
  return res.text();
}

/** One gauge sample's value, or `undefined` when the series is absent. */
function gauge(text: string, name: string, labels = ""): number | undefined {
  const line = text
    .split("\n")
    .find((l) => l.startsWith(labels ? `${name}{${labels}}` : `${name} `));
  return line === undefined ? undefined : Number(line.split(" ").pop());
}

describe("config forward-compat: unknown fields from a newer control plane", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;
  let yellowKeyId: string;
  let pkId: string;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp({});
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "fc-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    pkId = pk.id;
    await seed.createModel({
      display_name: "fc-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("an api_key document with an unknown field authenticates and is reported partially compatible", async (ctx) => {
    if (!etcdReachable || !app || !etcd) {
      ctx.skip();
      return;
    }

    // A document as a newer CP would write it: canonical api_key fields
    // plus one this DP version has never heard of.
    yellowKeyId = randomUUID();
    await etcd.put(
      `${app.etcdPrefix}/api_keys/${yellowKeyId}`,
      JSON.stringify({
        key_hash: CALLER_KEY_HASH,
        allowed_models: ["fc-model"],
        quota_profile: "gold",
      }),
    );

    let cfg: StatusConfig | undefined;
    await waitConfigPropagation(async () => {
      cfg = await getStatusConfig(app!);
      return (cfg.applied?.resource_counts.api_keys ?? 0) >= 1;
    });

    // The credential WORKS — the user journey the strict reader broke:
    // pre-#871 this row was whole-row rejected and the key 401'd
    // identically to "no such key".
    const proxy = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
    const chat = await proxy.chat({
