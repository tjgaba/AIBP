import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import {
  startMockOtlp,
  type CapturedSpan,
  type MockOtlp,
} from "../harness/otlp-mock.js";
import { metricDelta, scrapeMetrics } from "../harness/metrics.js";

// E2E (AIBP-Cloud#1279): the OTLP export is a real trace, not a bag of
// disconnected spans. One request — including a failover with a failed
// attempt — exports ONE trace: an HTTP SERVER span for the inbound
// request, a logical GenAI CLIENT span covering every upstream attempt,
// and one CLIENT child per attempt, all sharing a trace id, with
// nanosecond timestamps bracketed parent-over-child.
//
// The trust rules ride along: a valid inbound W3C `traceparent` continues
// the caller's trace (the SERVER span parents under it and carries the
// caller's `tracestate`); anything malformed starts a local trace; an
// inbound sampled=1 flag cannot force export past an exporter's
// `sample_rate: 0`; and the caller's trace context never reaches the
// upstream provider — on the standard pipeline even under a
// `forward_client_headers: ["*"]` glob, and on `/passthrough/*` where
// every unlisted header is otherwise forwarded verbatim.
//
// Delivery integrity: a transiently failing receiver sees the SAME span
// ids again on the retry — ids are frozen at emission time, not minted
// per encode.

const CALLER_PLAINTEXT = "sk-trace-hierarchy-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** A well-formed W3C traceparent the tests reuse. */
const REMOTE_TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736";
const REMOTE_PARENT_ID = "00f067aa0ba902b7";
const VALID_TRACEPARENT = `00-${REMOTE_TRACE_ID}-${REMOTE_PARENT_ID}-01`;

/** OTLP SpanKind values (opentelemetry-proto trace.proto). */
const KIND_SERVER = 2;
const KIND_CLIENT = 3;

async function waitForSpans(
  recv: MockOtlp,
  requestId: string,
  count: number,
  timeoutMs = 10_000,
): Promise<CapturedSpan[]> {
  const deadline = Date.now() + timeoutMs;
  const matching = () =>
    recv.spans.filter((s) => s.attributes["aibp.request_id"] === requestId);
  while (Date.now() < deadline) {
    const hits = matching();
    if (hits.length >= count) return hits;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(
    `expected ${count} spans for request_id=${requestId}, saw ${matching().length}`,
  );
}

const nanos = (value: string): bigint => BigInt(value);

/**
 * Cover the exporter pipelines' independent ~1s flush phases before
 * trusting a negative or exact-count assertion: a late batch (or a
 * duplicate one, if emission regressed) can land up to a flush interval
 * plus a retry after the first spans arrive.
 */
const settle = () => new Promise((r) => setTimeout(r, 2_500));

describe("trace hierarchy e2e (AIBP-Cloud#1279)", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const receivers: MockOtlp[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
      // The passthrough leg addresses a route, not a model.
      allowed_routes: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await Promise.all(receivers.map((r) => r.close()));
  });

  async function propagate(): Promise<void> {
    const canary = `sk-canary-trace-${Date.now()}-${Math.random()}`;
    await seed!.createApiKey({
      key_hash: createHash("sha256").update(canary).digest("hex"),
      allowed_models: ["*"],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${canary}` },
      });
      await res.text();
      return res.status === 200;
    });
  }

  async function createOpenAiModel(
    displayName: string,
    upstream: OpenAiUpstream,
    extraPk: Record<string, unknown> = {},
  ): Promise<void> {
    const providerKey = await seed!.createProviderKey({
      display_name: `${displayName}-pk`,
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
      ...extraPk,
    });
    await seed!.createModel({
      display_name: displayName,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: providerKey.id,
    });
  }

  function okUpstreamBody(id: string) {
    return {
      id,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model: "gpt-4o-mini",
      choices: [
        {
          index: 0,
          message: { role: "assistant", content: "ok" },
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 },
    };
  }

  async function driveChat(
    model: string,
    headers: Record<string, string> = {},
  ): Promise<string> {
    const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
        ...headers,
      },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: "trace me" }],
      }),
    });
    expect(res.status).toBe(200);
    const requestId = res.headers.get("x-aibp-request-id");
    expect(requestId).toBeTruthy();
    await res.text();
    return requestId!;
  }

  test("a failover request exports one trace: SERVER → logical CLIENT → attempt children", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }
    const otlp = await startMockOtlp();
    receivers.push(otlp);
    await seed.createObservabilityExporter({
      name: "trace-hier-otlp",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
    });

    const primary = await startOpenAiUpstream({
      status: 502,
      errorBody: { error: { message: "primary down", type: "server_error" } },
    });
    const secondary = await startOpenAiUpstream({
      nonStreamBody: okUpstreamBody("cmpl-trace-hier"),
    });
    upstreams.push(primary, secondary);
    await createOpenAiModel("trace-hier-primary", primary);
    await createOpenAiModel("trace-hier-secondary", secondary);
    await seed.createModel({
      display_name: "trace-hier-virtual",
      routing: {
        strategy: "failover",
        targets: [
          { model: "trace-hier-primary" },
          { model: "trace-hier-secondary" },
