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
import { slsLogsFor, startMockSls, waitForSlsLog, type MockSls } from "../harness/sls-mock.js";

// E2E for api7/aibp#617: a streaming ensemble whose judge stamps `usage` on
// more than one chunk (the Gemini/Vertex shape — cumulative counts on every
// chunk) must add the panel's usage to the client stream exactly once. The
// judge chunks are forwarded with their usage stripped and one synthesized
// terminal frame carries judge + panel, and the billed UsageEvents stay one
// per sub-call at the judge's final (not summed) counts.

const CALLER_PLAINTEXT = "sk-ensemble-multi-usage-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "ens-multi-usage-events";

const ENSEMBLE = "ens617-council";
const MEMBER_A = "ens617-member-a";
const MEMBER_B = "ens617-member-b";
const JUDGE = "ens617-judge";

// Each panel member: prompt 5 / completion 11 / total 16 ⇒ panel sum 10/22/32.
const PANEL_BODY = {
  id: "chatcmpl-panel",
  object: "chat.completion",
  created: 0,
  model: "panel-upstream",
  choices: [
    { index: 0, message: { role: "assistant", content: "a panel answer" }, finish_reason: "stop" },
  ],
  usage: { prompt_tokens: 5, completion_tokens: 11, total_tokens: 16 },
};

// Judge: cumulative usage on every chunk, final 30 / 7 / 37.
const judgeChunk = (delta: object, finish: string | null, completion: number) =>
  JSON.stringify({
    id: "chatcmpl-judge",
    object: "chat.completion.chunk",
