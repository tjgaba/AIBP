import { createHash, randomUUID } from "node:crypto";
import { expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";
import { metricDelta, scrapeMetrics } from "../harness/metrics.js";

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value !== null && typeof value === "object") {
    return `{${Object.entries(value)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
      .map(([key, child]) => `${JSON.stringify(key)}:${canonical(child)}`)
      .join(",")}}`;
  }
  return JSON.stringify(value);
}

function digest(rows: Map<string, string>): string {
  const hash = createHash("sha256");
  for (const key of [...rows.keys()].sort()) {
    const raw = rows.get(key)!;
    let value: string;
    try {
      value = canonical(JSON.parse(raw));
    } catch {
      value = raw;
    }
    hash.update(`${key}\0${value}\n`);
  }
  return hash.digest("hex");
}

test("configuration digests match the written rows through updates, rejection, deletion and resync", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) {
    ctx.skip();
    return;
  }
  const upstream = await startOpenAiUpstream();
  let app: SpawnedApp | undefined;
  try {
    app = await spawnApp();
    const prefix = app.etcdPrefix;
    const rows = new Map<string, string>();
    const provider = randomUUID();
    const modelKey = (i: number) =>
      `${prefix}/models/00000000-0000-4000-8000-${String(i).padStart(12, "0")}`;
    const model = (i: number) => JSON.stringify({
