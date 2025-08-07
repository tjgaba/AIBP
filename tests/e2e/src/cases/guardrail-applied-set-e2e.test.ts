import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `UsageEvent.applied_guardrails` names the guardrails that governed a
// request on every surface that resolves a guardrail chain — refused or not
// (api7/aibp#1030, #543).
//
// The field is how a Logs reader sees WHICH policy governed a row. It was
// written by chat, messages, /mcp and /a2a on every path, but the
// single-attempt family built its failure row without it — so the one row an
// operator is certain to open, a guardrail refusal, said `guardrail_blocked:
// true` while claiming that no guardrail governed the request. `/v1/responses`,
// the passthrough routes, `/v1/realtime` and the jobs surface dropped it on
// the success path as well.
//
// One env-scoped keyword row governs everything here. Each surface addresses
// its own model, so its row is found by `requested_model` — independent of
// the field under test — and every refusal is checked for the block flag as
// well, so a row that proves the field also proves it came from the refusal.

const KEY = "sk-guardrail-applied-set-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "guardrail-applied-set";

const FORBIDDEN = "appliedsetsentinel";
const ROUTE = "gas-tunnel";

/** What the one attached row contributes to every governed request. */
const APPLIED = [{ hook: "input", kind: "keyword" }];

const responsesBody = {
  id: "resp_gas",
  object: "response",
  status: "completed",
  model: "mock-model",
  output: [
    {
      type: "message",
      id: "msg_gas",
      role: "assistant",
      content: [{ type: "output_text", text: "fine" }],
    },
  ],
  usage: { input_tokens: 3, output_tokens: 1, total_tokens: 4 },
};

interface RealtimeUpstream {
  port: number;
  close(): Promise<void>;
}

/** Answers every client frame with a usage-bearing `response.done`. */
async function startRealtimeUpstream(): Promise<RealtimeUpstream> {
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.on("message", () => {
      socket.send(
        JSON.stringify({
          type: "response.done",
          response: { usage: { input_tokens: 2, output_tokens: 1 } },
        }),
      );
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    close: () =>
      new Promise<void>((resolve, reject) => wss.close((e) => (e ? reject(e) : resolve()))),
  };
}

describe("applied_guardrails on every guardrail-governed surface", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let upstream: OpenAiUpstream | undefined;
  let realtime: RealtimeUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    upstream = await startOpenAiUpstream({ nonStreamBody: responsesBody });
    realtime = await startRealtimeUpstream();

    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "gas-sls",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });

    const openaiPk = await seed.createProviderKey({
      display_name: "gas-openai-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    const anthropicPk = await seed.createProviderKey({
      display_name: "gas-anthropic-pk",
      secret: "sk-mock",
      api_base: upstream.baseUrl,
      provider: "anthropic",
      adapter: "anthropic",
    });
    const alibabaPk = await seed.createProviderKey({
      display_name: "gas-alibaba-pk",
      secret: "sk-mock",
      api_base: upstream.baseUrl,
      provider: "alibaba",
    });
    const realtimePk = await seed.createProviderKey({
      display_name: "gas-realtime-pk",
      secret: "sk-mock",
      api_base: `http://127.0.0.1:${realtime.port}/v1`,
    });
    const model = (
