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

// E2E for AIBP-Cloud#1435: `/v1/messages/count_tokens` records the
// requests it serves and the ones it refuses.
//
// The route shipped deliberately unmetered — it generates nothing, so
// there is nothing to bill — and that was read as "emits nothing", which
// is a different statement. It forwards the caller's entire `system` +
// `messages` + `tools` payload to a real provider, and #1064 made it
// refusable by an input guardrail. So a refusal was a 422 the caller
// definitely saw and the Logs "Guardrail blocks" view could not find:
// nine handler families gained the flag in #1065, this one had no event
// to put it on.
//
// Both halves are asserted here because only the pair pins the design.
// The refusal must be findable; the SUCCESS must be findable too and must
// still bill nothing — the `{"input_tokens": N}` a caller gets back is a
// measurement of a prompt, not tokens an upstream consumed, and copying it
// into `prompt_tokens` would charge for a free call and double-count the
// prompt once the caller issues the real `/v1/messages`.
//
// Read back off a real Aliyun-SLS export from a real `aibp` binary, so
// what is asserted is the row a consumer receives.

const CALLER_PLAINTEXT = "sk-ct-usage-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "LTAI_mock_ak";
const MOCK_AK_SECRET = "mock_ak_secret";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "count-tokens-usage";

const FORBIDDEN_WORD = "counttokensentinel";
const MODEL_ALIAS = "ctu-e2e";
const UPSTREAM_MODEL_ID = "claude-haiku-4-5-20251001";

// The route emits no captured content, so a row cannot be found by a marker
// planted in the prompt the way the sibling specs do. `x-aibp-request-id`
// is the anchor instead: `ensure_request_id` is the outermost layer and
// stamps it onto every response, short-circuited 4xx included, and it IS
// the telemetry `request_id` — so each assertion pins the row its own
// request produced rather than any row that happens to share a status.
const rowsForRequest = (sls: MockSls, requestId: string) =>
  slsLogsFor(sls, LOGSTORE).filter((l) => l.get("request_id") === requestId);

describe("count_tokens usage e2e: served and refused requests both leave a row (#1435)", () => {
  let upstream: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let app: SpawnedApp | undefined;
  let etcdReachable = false;

  async function countTokens(
    text: string,
  ): Promise<{ status: number; requestId: string }> {
    const res = await fetch(`${app!.proxyUrl}/v1/messages/count_tokens`, {
      method: "POST",
      headers: {
        "x-api-key": CALLER_PLAINTEXT,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
      },
