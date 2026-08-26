import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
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

// AIBP-Cloud#1013: non-200 requests must also record the (post-mask)
// request body in full-content SLS logs — previously content was attached
// only on the 200 success path, so a 4xx/5xx row showed status + error
// class but never WHAT was sent, making triage guesswork. This drives a
// real `aibp` binary + etcd against a hard-failing mock upstream and a
// keyword guardrail, and reads the delivered SLS protobuf back:
//
//   1. upstream failure (chat)        → record carries `input_messages`
//   2. guardrail input block 422      → record carries `input_messages`
//   3. 403 model-forbidden            → record exists WITHOUT any content
//      (auth-class failures stay body-less by design)
//   4. /v1/messages upstream failure  → record carries `input_messages`
//   5. /v1/responses upstream failure → record carries `input_messages`
//
// A metadata_only exporter runs alongside and must never see any prompt.

const CALLER_PLAINTEXT = "sk-failure-content-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "LTAI_mock_ak";
const MOCK_AK_SECRET = "mock_ak_secret";
const SLS_PROJECT = "aibp-e2e-obs";
const FULL_LOGSTORE = "failure-content-full";
const META_LOGSTORE = "failure-content-meta";

const FORBIDDEN_WORD = "failurecontentforbidden";
const UPSTREAM_FAIL_SENTINEL = "upstream-fail-prompt-7c1d2e";
const GUARDRAIL_SENTINEL = `${FORBIDDEN_WORD} plus context 4b9f0a`;
const FORBIDDEN_MODEL_SENTINEL = "forbidden-model-prompt-9e3a1b";
const MESSAGES_SENTINEL = "messages-fail-prompt-5d8c4f";
const RESPONSES_SENTINEL = "responses-fail-prompt-2a6e9d";
const GROUP_SENTINEL = "group-all-failed-prompt-8f2b6c";
const RECOVER_SENTINEL = "group-recovered-prompt-3c7d1a";
const EMAIL = "dana@example.com";
const CN_ID = "11010519491231002X"; // valid ISO 7064 MOD 11-2 check digit
const MASKED_BLOCK_SENTINEL = "masked-block-prompt-6a4e8b";

/** Decode every log delivered to `logstore` into flat key→value maps. */
function logsFor(sls: MockSls, logstore: string): Map<string, string>[] {
  return slsLogsFor(sls, logstore);
}

/** Poll until a FULL_LOGSTORE log matching `pred` arrives (or time out). */
async function waitForLog(
  sls: MockSls,
  pred: (l: Map<string, string>) => boolean,
  what: string,
  timeoutMs = 10_000,
): Promise<Map<string, string>> {
  return waitForSlsLog(sls, FULL_LOGSTORE, pred, what, timeoutMs);
}

// -------------------------------------------------------------------------

describe("sls e2e: failed requests record the request body (#1013)", () => {
  let okUpstream: OpenAiUpstream | undefined;
  let failUpstream: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let app: SpawnedApp | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    // Healthy upstream — used only to gate config propagation.
    okUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-ok",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "fine" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
      },
    });
    // Hard-failing upstream: every call returns 500.
    failUpstream = await startOpenAiUpstream({
      status: 500,
      errorBody: { error: { message: "mock upstream exploded", type: "server_error" } },
    });

    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: MOCK_AK_ID,
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: MOCK_AK_SECRET,
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.createObservabilityExporter({
      name: "sls-failure-full",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: FULL_LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "full",
    });
    await seed.createObservabilityExporter({
      name: "sls-failure-meta",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: META_LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });

    const okPk = await seed.createProviderKey({
      display_name: "failure-content-ok-pk",
      secret: "sk-mock",
      api_base: `${okUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "failure-content-ok",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: okPk.id,
    });
    const failPk = await seed.createProviderKey({
      display_name: "failure-content-fail-pk",
      secret: "sk-mock",
      api_base: `${failUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "failure-content-fail",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: failPk.id,
      // Keep the failing target in rotation across tests — a cooldown
      // would silently shrink the routing groups below to one target.
      cooldown: { enabled: false },
    });
    // A model the caller is NOT allowed to use (403 case).
