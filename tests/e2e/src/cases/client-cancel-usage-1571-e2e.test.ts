import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// AIBP-Cloud#1571: a caller that gives up before the response head is
// written left NO row in the usage log. Every endpoint emits from the tail of
// its own handler, and axum drops that future when the client disconnects —
// so a request that reached a provider and kept it busy was invisible to the
// control plane, which is the case an operator most needs to see (the usual
// reason a caller gives up is a long time to first token).
//
// The scenario is deliberately a ROUTING group: the group is what the caller
// addressed and the target is what the gateway was waiting on, and a single
// `direct` model — which every earlier cancel test used — makes those two
// identities the same value, so it cannot tell a correct row from one that
// reports the group where the target belongs.
const CALLER_PLAINTEXT = "sk-cancel-1571-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-cancel-1571";

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "cancel-events";

const GROUP = "c1571-group";
/** A passthrough route onto the same slow upstream: a surface with no model. */
const ROUTE = "c1571-tunnel";
const TARGET = "c1571-target";
const UPSTREAM_MODEL = "gpt-4o-mini";
/** A direct model on a fast upstream, for the success-path line below. */
const FAST_MODEL = "c1571-fast";
const FAST_UPSTREAM_MODEL = "gpt-4o-fast";
/** A direct model on an upstream that trickles its stream, for the
 *  mid-stream abandon below — the head IS written there, which is the
 *  ending the handler tail used to log as a `200`. */
const STREAM_MODEL = "c1571-stream";
const STREAM_UPSTREAM_MODEL = "gpt-4o-stream";

describe("client cancel before the response head (AIBP-Cloud#1571)", () => {
  let etcdReachable = false;
  let slow: OpenAiUpstream | undefined;
  let fast: OpenAiUpstream | undefined;
  let trickle: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let app: SpawnedApp | undefined;
  let targetModelId = "";
  let providerKeyId = "";
  let fastProviderKeyId = "";
  let streamProviderKeyId = "";

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    // Long enough that the caller is certainly still waiting when it aborts,
    // and that the gateway never gets a head to forward.
    slow = await startOpenAiUpstream({
      responseDelayMs: 30_000,
      streamEvents: ["[DONE]"],
    });
    fast = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-c1571",
        object: "chat.completion",
        created: 1_700_000_000,
        model: FAST_UPSTREAM_MODEL,
        choices: [
          { index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });
    // Half a second between events, so a caller can read the first one and
    // abort while the rest is still coming — the mid-stream ending.
    trickle = await startOpenAiUpstream({
      eventDelayMs: 500,
      streamEvents: [
        JSON.stringify({
          id: "chatcmpl-c1571-stream",
          object: "chat.completion.chunk",
          created: 1_700_000_000,
          model: STREAM_UPSTREAM_MODEL,
          choices: [{ index: 0, delta: { role: "assistant", content: "one" } }],
        }),
        JSON.stringify({
          id: "chatcmpl-c1571-stream",
          object: "chat.completion.chunk",
          created: 1_700_000_000,
          model: STREAM_UPSTREAM_MODEL,
          choices: [{ index: 0, delta: { content: "two" } }],
        }),
        JSON.stringify({
          id: "chatcmpl-c1571-stream",
          object: "chat.completion.chunk",
          created: 1_700_000_000,
          model: STREAM_UPSTREAM_MODEL,
          choices: [{ index: 0, delta: { content: "three" }, finish_reason: "stop" }],
        }),
        "[DONE]",
      ],
    });
    sls = await startMockSls();

    app = await spawnApp({
      // The access-log line is `tracing::info!`; the harness default of
      // `warn` would leave it unwritten and the assertion below vacuous.
      logLevel: "info",
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-cancel",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    const pk = await seed.createProviderKey({
      display_name: "c1571-pk",
      secret: PROVIDER_SECRET,
      api_base: `${slow.baseUrl}/v1`,
    });
    providerKeyId = pk.id;
    await seed.createModel({
      display_name: GROUP,
      routing: { strategy: "failover", targets: [{ model: TARGET }] },
    });
    const target = await seed.createModel({
      display_name: TARGET,
      provider: "openai",
      model_name: UPSTREAM_MODEL,
      provider_key_id: pk.id,
    });
    targetModelId = target.id;
    const fastPk = await seed.createProviderKey({
      display_name: "c1571-fast-pk",
      secret: PROVIDER_SECRET,
