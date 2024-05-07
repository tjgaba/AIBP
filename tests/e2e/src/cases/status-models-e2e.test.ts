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

// E2E for `GET /status/models` on the dedicated metrics/status listener:
// the per-model runtime health view (cooldown / background-check state) as
// an operational read that does not depend on the admin listener. While
// both endpoints exist, the status-listener response must be exactly the
// admin listener's `GET /admin/v1/models/status` response — same JSON,
// same ordering — which these cases pin against the live gateway in both
// resource-source modes (etcd watch and standalone file).

const CALLER_PLAINTEXT = "sk-status-models-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

async function fetchStatusModels(
  app: SpawnedApp,
): Promise<{ raw: string; rows: Array<Record<string, unknown>>; contentType: string | null }> {
  const res = await fetch(`${app.metricsUrl}/status/models`);
  expect(res.status).toBe(200);
  const raw = await res.text();
  return {
    raw,
    rows: JSON.parse(raw) as Array<Record<string, unknown>>,
    contentType: res.headers.get("content-type"),
  };
}

async function fetchAdminModelStatuses(
  app: SpawnedApp,
): Promise<{ raw: string; rows: Array<Record<string, unknown>>; contentType: string | null }> {
  const res = await fetch(`${app.adminUrl}/admin/v1/models/status`, {
    headers: { authorization: `Bearer ${app.adminKey}` },
  });
  expect(res.status).toBe(200);
  const raw = await res.text();
  return {
    raw,
    rows: JSON.parse(raw) as Array<Record<string, unknown>>,
    contentType: res.headers.get("content-type"),
  };
}

describe("status/models: etcd mode — equivalence with the admin endpoint", () => {
  let app: SpawnedApp | undefined;
  let authFailUpstream: OpenAiUpstream | undefined;
  let stableUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;
  let authFailModelID = "";
  let stableModelID = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    authFailUpstream = await startOpenAiUpstream({
      status: 401,
      errorBody: {
        error: { message: "Incorrect API key provided", type: "invalid_request_error" },
      },
    });
    stableUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-status-models-stable",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
