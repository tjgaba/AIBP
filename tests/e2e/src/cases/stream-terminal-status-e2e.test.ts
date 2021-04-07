import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MetricSample,
  type MockSls,
  type OpenAiUpstream,
  type OpenAiUpstreamOptions,
  type SpawnedApp,
} from "../harness/index.js";

// A streamed response's request families — `aibp_proxy_requests_total`,
// `aibp_proxy_failed_requests_total`, `aibp_llm_requests_total` and their
// duration histograms — are recorded when the STREAM ends, under the status
// it ended on: 200 delivered, 499 the caller walked away, 502 the upstream
// broke after the head, 504 a read timeout. The same status the request's
// usage event and access-log line carry. Recording them when the response
// head went out counted every one of those as a 200 success.
//
// The end-of-stream latency histograms carry the same status, and the
// access log and the usage event name a failure's `error_class` with
// one vocabulary, whatever the response shape.

const CALLER_PLAINTEXT = "sk-stream-terminal-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "stream-terminal-events";

const UPSTREAM_MODEL = "gpt-4o-mini";

function chunk(content: string, finish: string | null = null): string {
  return JSON.stringify({
    id: "chatcmpl-terminal",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: UPSTREAM_MODEL,
    choices: [{ index: 0, delta: { content }, finish_reason: finish }],
    ...(finish ? { usage: { prompt_tokens: 3, completion_tokens: 3, total_tokens: 6 } } : {}),
  });
}

const FULL_STREAM = [chunk("one "), chunk("two "), chunk("three", "stop"), "[DONE]"];

/** One model per scenario, each on its own upstream, so no assertion can
 *  pick up another scenario's samples. */
const SCENARIOS: Record<string, OpenAiUpstreamOptions & { model?: Record<string, unknown> }> = {
  // Delivered to the end; slow enough between events that a caller can
  // read the first and hang up with the rest still coming.
  "st-ok": { streamEvents: FULL_STREAM, eventDelayMs: 300 },
  "st-cancel": { streamEvents: FULL_STREAM, eventDelayMs: 500 },
  // Two events, then the upstream drops the connection — after the
  // gateway's 200 head is on the wire.
  "st-break": { streamEvents: FULL_STREAM, eventDelayMs: 100, disconnectAfterEvents: 2 },
  // First event fast, then a gap longer than the model's stream read
  // timeout.
  "st-stall": {
    streamEvents: FULL_STREAM,
    eventDelayMs: 3_000,
    model: { stream_timeout: 400 },
  },
  "ns-timeout": {
    responseDelayMs: 3_000,
    nonStreamBody: { id: "late" },
    model: { timeout: 300 },
  },
  // An upstream that answers 500 before any head, once streamed and once
  // not — the two must be named alike.
  "ns-500": { status: 500, errorBody: { error: { message: "boom", type: "server_error" } } },
  "st-500": { status: 500, errorBody: { error: { message: "boom", type: "server_error" } } },
  // For the non-streamed cancel: the upstream is still thinking when the
  // caller leaves.
  "ns-slow": { responseDelayMs: 30_000, nonStreamBody: { id: "never" } },
  // The /v1/messages family over the same kinds of stream.
  "msg-ok": { streamEvents: FULL_STREAM, eventDelayMs: 300 },
  "msg-cancel": { streamEvents: FULL_STREAM, eventDelayMs: 500 },
  "msg-break": { streamEvents: FULL_STREAM, eventDelayMs: 100, disconnectAfterEvents: 2 },
};

const CHAT = "/v1/chat/completions";
const MESSAGES = "/v1/messages";

describe("streamed responses record their terminal status", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  const upstreams: Record<string, OpenAiUpstream> = {};

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    for (const [name, opts] of Object.entries(SCENARIOS)) {
      const { model: _model, ...upstreamOpts } = opts;
      upstreams[name] = await startOpenAiUpstream(upstreamOpts);
    }
    sls = await startMockSls();
    app = await spawnApp({
      // The access-log line is `tracing::info!`.
      logLevel: "info",
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(new EtcdClient(), app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-stream-terminal",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: "aibp-e2e-obs",
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });
    for (const [name, opts] of Object.entries(SCENARIOS)) {
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        secret: "sk-mock",
        api_base: `${upstreams[name].baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: UPSTREAM_MODEL,
        provider_key_id: pk.id,
        // A failure must not take the model out of rotation for the next
        // scenario that reuses nothing but its config.
        cooldown: { enabled: false },
