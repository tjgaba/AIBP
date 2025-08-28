import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: a customer-fixable upstream-config error must surface to the
// client as a 400, not a 500 (#367). The scenario is the issue's own
// example — a family-adapter vendor (openrouter) admitted without an
// api_base: the family bridge refuses to fall back to api.openai.com
// and errors before dispatch. A 5xx would tell SDKs to retry and
// monitoring to alert on a server fault, when the fix is on the
// operator's side (populate api_base on the ProviderKey).

const CALLER_PLAINTEXT = "sk-invalid-config-400";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("invalid upstream config maps to 400 e2e", () => {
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

