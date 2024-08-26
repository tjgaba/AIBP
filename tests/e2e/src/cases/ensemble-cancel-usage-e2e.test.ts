import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  slsLogsFor,
  waitConfigPropagation,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// An ensemble whose caller hangs up after the panel answered but before the
// judge did: both panel members already round-tripped their upstreams, so the
// request owes their usage rows next to its 499 row, and their tokens count
// against the caller's rate limit like a completed request's would.
const PROVIDER_SECRET = "sk-mock-ensemble-cancel";
const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "ensemble-cancel-events";

const NONSTREAM_CALLER = "sk-ensemble-cancel-nonstream";
const STREAM_CALLER = "sk-ensemble-cancel-stream";
const COUNCIL = "ec-council";
const PANEL_USAGE = { prompt_tokens: 5, completion_tokens: 11, total_tokens: 16 };

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

function panelBody(id: string) {
  return {
    id,
    object: "chat.completion",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [
      { index: 0, message: { role: "assistant", content: `answer ${id}` }, finish_reason: "stop" },
    ],
    usage: PANEL_USAGE,
  };
}

describe("an ensemble abandoned after its panel answered", () => {
  let etcdReachable = false;
  let panelA: OpenAiUpstream | undefined;
  let panelB: OpenAiUpstream | undefined;
  let judge: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let app: SpawnedApp | undefined;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    panelA = await startOpenAiUpstream({ nonStreamBody: panelBody("chatcmpl-ec-a") });
    panelB = await startOpenAiUpstream({ nonStreamBody: panelBody("chatcmpl-ec-b") });
    // Never answers within the test: the caller is gone long before.
    judge = await startOpenAiUpstream({ responseDelayMs: 30_000, streamEvents: ["[DONE]"] });
    sls = await startMockSls();

    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-ensemble-cancel",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    for (const [name, upstream] of [
      ["ec-panel-a", panelA],
