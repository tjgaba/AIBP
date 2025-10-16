import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type McpUpstream,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: every model-serving request leaves a usage event — the record the
// console Logs and budgets read — even when there is nothing to bill:
//   - a Cohere rerank, whose upstream reports search units and no tokens;
//   - a request the gateway answers 501 itself because the provider lacks
//     the capability, so no upstream call is made;
//   - an MCP tool call whose upstream result the gateway cannot read back
//     (it outgrows the body cap), answered 502 after the call went out.
// Each records zero tokens.
//
// The body cap is lowered so the MCP tool result outgrows it.
const BODY_LIMIT = 65_536;

const CALLER = "sk-usage-event-every-request";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "usage-event-every-request";
const auth = { authorization: `Bearer ${CALLER}`, "content-type": "application/json" };

// Cohere `rerank-v3.5`'s live response shape: no `input_tokens`.
const COHERE_RERANK = {
  id: "rerank-cohere-live",
  results: [
    { index: 1, relevance_score: 0.91 },
    { index: 0, relevance_score: 0.12 },
  ],
  meta: { api_version: { version: "2" }, billed_units: { search_units: 1 } },
};

describe("a usage event for every request", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let cohere: OpenAiUpstream | undefined;
  let mcp: McpUpstream | undefined;
  let otlp: MockOtlp | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    otlp = await startMockOtlp();
    cohere = await startOpenAiUpstream({ nonStreamBody: COHERE_RERANK });
    mcp = await startMcpUpstream("big", {
      reportContent: { summary: "done", log: "x".repeat(4 * BODY_LIMIT), structuredLog: "ok" },
    });
    app = await spawnApp({
      requestBodyLimitBytes: BODY_LIMIT,
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-usage-event-every-request",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aibp-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });

    await seed.createObservabilityExporter({
      name: "otlp-usage-event-every-request",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
    });

    // A video provider the gateway does not implement: it answers 501
    // itself, with no upstream call.
    const videoPk = await seed.createProviderKey({
      display_name: "every-request-video",
      secret: "sk-mock",
      provider: "minimax",
      api_base: "http://127.0.0.1:9",
    });
    await seed.createModel({
      display_name: "every-request-video",
      provider: "minimax",
      model_name: "video-01",
      provider_key_id: videoPk.id,
    });

    const coherePk = await seed.createProviderKey({
      display_name: "every-request-cohere",
      secret: "cohere-mock-key",
      provider: "cohere",
      adapter: "openai",
      api_base: cohere.baseUrl,
    });
    await seed.createModel({
