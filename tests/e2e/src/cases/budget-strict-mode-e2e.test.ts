import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  scrapeMetrics,
  spawnApp,
  startMockControlPlane,
  startOpenAiUpstream,
  sumMetric,
  waitConfigPropagation,
  type MockControlPlane,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a managed gateway under `budget_policy.fail_mode: closed`.
//
// The control plane's spend counters are fed only by the usage events this
// gateway delivers, so once delivery has failed for `closed_grace_seconds`
// a budget that reads "not exhausted" can no longer be trusted. Everything a
// budget applies to is then answered 503 `budget_unverified` — a key with a
// budget, an upstream whose provider key has one — while traffic no budget
// covers carries on. A POST that reaches the control plane again lifts it.
//
// It also pins that budgets are decided locally: the stand-in control plane
// never sees a per-request budget query.

const hash = (plaintext: string) => createHash("sha256").update(plaintext).digest("hex");
const GRACE_SECONDS = 8;
const KEYS = { budgeted: "sk-bs-e2e-budgeted", plain: "sk-bs-e2e-plain", sentinel: "sk-bs-e2e-sentinel" };

describe("strict budget mode follows usage delivery", () => {
  let cp: MockControlPlane | undefined;
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  const chat = (key: string, model: string) =>
    new ProxyClient(app!.proxyUrl, key).chat({ model, messages: [{ role: "user", content: "hi" }] });
  const unhealthySeconds = async () =>
    sumMetric(await scrapeMetrics(app!.metricsUrl), "aibp_usage_delivery_unhealthy_seconds");

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

