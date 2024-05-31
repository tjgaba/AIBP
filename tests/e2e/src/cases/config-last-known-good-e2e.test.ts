import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startEtcdRelay,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for RED last-known-good retention (issue #871, PR 2). When an etcd
// document is updated to bytes this data-plane version cannot represent
// (RED — schema violation), the previously accepted value must keep
// serving real traffic for as long as the etcd key exists:
//
// - immediately after the rejected watch update (already true pre-PR);
// - across a full restart, which replays the snapshot cache AND runs a
//   fresh load_all + resync against the still-rejected etcd bytes — the
//   two paths that used to silently drop the row (the "cliff");
// - with the staleness observable every cycle: `rejected[]` on
//   `GET /status/config` carries `serving_stale_since` (stable across
//   the restart) and a recomputed `serving_stale_age_seconds`, and the
//   metrics listener exposes a per-kind stale-served gauge;
// - until the etcd key is DELETED, at which point the pinned value dies
//   with it — retention must never outlive the key.

const CALLER_PLAINTEXT = "sk-last-known-good-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

interface StatusConfig {
  state: string;
  source: { connected: boolean };
  applied?: { resource_counts: Record<string, number> };
  rejected: Array<{
    resource_kind: string;
    resource_id: string;
    serving_stale_since?: string;
    serving_stale_age_seconds?: number;
  }>;
  partially_compatible: Array<{ resource_kind: string; field: string; count: number }>;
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

describe("config last-known-good: rejected updates keep serving across resync and restart", () => {
  let app: SpawnedApp | undefined;
  const stoppedApps: SpawnedApp[] = [];
  let upstream: OpenAiUpstream | undefined;
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;
  let cacheDir: string | undefined;

  const etcdPrefix = `/aibp-e2e-lkg-${randomUUID()}`;
  let modelId: string;
  let modelKey: string;
  let staleSinceBeforeRestart: string | undefined;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    cacheDir = await mkdtemp(join(tmpdir(), "aibp-lkg-cache-"));
    app = await spawnApp({
      etcdPrefix,
      snapshotCachePath: join(cacheDir, "config_cache.json"),
    });

    const seed = new SeedClient(etcd, etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "lkg-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
