import { spawn, type ChildProcess } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { stringify as yamlStringify } from "yaml";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePorts,
  spawnApp,
  startOpenAiUpstream,
  suiteThreadPerCore,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const BIN_PATH =
  process.env.AIBP_BIN ?? join(process.cwd(), "..", "..", "target", "debug", "aibp");

// E2E for the load-observability contract: `GET /status/config`,
// `GET /status/ready`, and the `aibp_config_*` Prometheus series on the
// dedicated metrics/status listener. Exercises both load paths (etcd watch
// and standalone file) against the real binary — the endpoints report the
// gateway's own internal load state, so these are source-blind black-box
// checks of the observable contract.

const CALLER_PLAINTEXT = "sk-status-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

interface StatusConfig {
  state: string;
  source: {
    type: string;
    connected?: boolean;
    observed_revision?: number;
    source_hash?: string;
    observed_at?: string;
  };
  applied?: {
    applied_revision?: number;
    config_hash: string;
    apply_seq: number;
    applied_at: string;
    resource_counts: Record<string, number>;
  };
  last_reload?: { successful: boolean; at: string };
  last_failure: { at: string; last_error_kind: string; last_error: string } | null;
  rejected: Array<{
    resource_kind: string;
    resource_id: string;
    last_error_kind: string;
    last_error: string;
    first_seen_at: string;
    last_seen_at: string;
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

/** Value of a single-sample (no-label) gauge line from a scrape. */
function gaugeValue(scrapeText: string, metric: string): number | undefined {
  for (const line of scrapeText.split("\n")) {
    if (line.startsWith(`${metric} `)) {
      const v = Number(line.slice(metric.length + 1).trim());
      if (!Number.isNaN(v)) return v;
    }
  }
  return undefined;
}

function configHashValue(scrapeText: string): string | undefined {
  return scrapeText.match(/aibp_config_hash_info\{hash="([0-9a-f]{64})"\} 1/)?.[1];
}

describe("status/config: etcd watch source", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "status-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "status-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["status-model"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("clean config reports synced with revisions and resource counts", async (ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }

    let cfg: StatusConfig | undefined;
    // "synced" alone races the seed: the state flips synced on an EARLY
    // revision before all three seeded resources are applied, and the
    // count asserts below then read undefined. Wait until the applied
    // snapshot actually contains the seeded resources.
    await waitConfigPropagation(async () => {
      cfg = await getStatusConfig(app!);
      return (
        cfg.state === "synced" &&
        cfg.applied?.resource_counts.models === 1 &&
        cfg.applied?.resource_counts.provider_keys === 1 &&
        cfg.applied?.resource_counts.api_keys === 1
      );
    });

    expect(cfg!.source.type).toBe("etcd");
    expect(cfg!.source.connected).toBe(true);
    // observed >= applied revision, both present in etcd mode.
    expect(typeof cfg!.source.observed_revision).toBe("number");
    expect(typeof cfg!.applied?.applied_revision).toBe("number");
    expect(cfg!.source.observed_revision!).toBeGreaterThanOrEqual(
      cfg!.applied!.applied_revision!,
    );
    expect(cfg!.source.source_hash).toMatch(/^[0-9a-f]{64}$/);
    expect(cfg!.applied!.config_hash).toMatch(/^[0-9a-f]{64}$/);
    // Clean load: applied hash equals the observed source hash.
    expect(cfg!.applied!.config_hash).toBe(cfg!.source.source_hash);
    expect(cfg!.applied!.resource_counts.models).toBe(1);
    expect(cfg!.applied!.resource_counts.provider_keys).toBe(1);
    expect(cfg!.applied!.resource_counts.api_keys).toBe(1);
    expect(cfg!.last_reload?.successful).toBe(true);
    expect(cfg!.last_failure).toBeNull();
    expect(cfg!.rejected).toHaveLength(0);
  });

  test("metrics listener exposes aibp_config_* series", async (ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }
    await waitConfigPropagation(async () => (await getStatusConfig(app!)).state === "synced");

    const text = await scrape(app);
    expect(gaugeValue(text, "aibp_config_last_reload_successful")).toBe(1);
    expect(gaugeValue(text, "aibp_config_source_connected")).toBe(1);
