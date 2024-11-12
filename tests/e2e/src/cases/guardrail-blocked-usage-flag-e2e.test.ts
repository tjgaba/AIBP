import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#1428: a guardrail refusal on /v1/responses must be
// findable under `guardrail_blocked = true`.
//
// The report: an input guardrail attached to the model a caller addresses
// refuses the request with 422 `content_filter`, and the usage row it
// produces carries `guardrail_blocked` at its `false` default. The row IS
// in the unfiltered feed, so the dashboard's Logs "Guardrail blocks" view
// — whose whole predicate is `guardrail_blocked = true` — comes back empty
// while the caller is being refused. To an operator that reads as "the
// gateway records no guardrail activity at all", which is a worse answer
// than a missing row.
//
// Driven over the four combinations the report names — direct model or
// routing-group parent, streaming or not — because they take different
// code inside the handler even though the input hook runs before target
// selection on all four. Read back off a real Aliyun-SLS export from a
// real `aibp` binary, so what is asserted is the row a consumer actually
// receives, not an in-process struct.
//
// The clean control at the end is what gives the four assertions meaning:
// the same models and the same guardrail, text it does not match, must
// produce a row with the flag OFF. A flag that merely tracked "a guardrail
// was configured" — or "the request failed" — would pass the first four
// and fail that one.

const CALLER_PLAINTEXT = "sk-guardrail-blocked-flag-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "LTAI_mock_ak";
const MOCK_AK_SECRET = "mock_ak_secret";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "guardrail-blocked-flag";

const FORBIDDEN_WORD = "blockedflagsentinel";
const DIRECT_MODEL = "gbf-direct";
const GROUP_MODEL = "gbf-group";

/** Each blocked probe plants a unique marker so its row can be found. */
interface Probe {
  model: string;
  stream: boolean;
  marker: string;
}

const PROBES: Probe[] = [
  { model: DIRECT_MODEL, stream: false, marker: "gbf-direct-nonstream-4a91" },
  { model: DIRECT_MODEL, stream: true, marker: "gbf-direct-stream-7c02" },
  { model: GROUP_MODEL, stream: false, marker: "gbf-group-nonstream-2e58" },
  { model: GROUP_MODEL, stream: true, marker: "gbf-group-stream-9b13" },
];

describe("guardrail_blocked e2e: a /v1/responses refusal reaches the Blocked view (#1428)", () => {
  let upstream: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let app: SpawnedApp | undefined;
  let etcdReachable = false;

  async function responses(
    model: string,
    input: string,
    stream: boolean,
  ): Promise<Response> {
    const res = await fetch(`${app!.proxyUrl}/v1/responses`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
