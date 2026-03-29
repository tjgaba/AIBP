import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { gunzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import {
  metricDelta,
  scrapeMetrics,
  type MetricSample,
} from "../harness/metrics.js";

// E2E: a passthrough route reports EVERY token dimension the exchange
// carried, not just the canonical prompt/completion pair.
//
// A route that auto-detects a first-class envelope must meter what the
// typed endpoint serving that envelope would: `UsageEvent` has seven token
// fields and cp-api prices the cache ones at their own rates (cache-write
// ~1.25x prompt, cache-read ~0.10x), so dropping them makes a cached
// workload — the dominant shape for IDE agent traffic, where the cache read
// can be 98% of the prompt — unpriceable and invisible.
//
// Three journeys, one per usage shape a route actually meets:
//
//   1. OPAQUE stream, server-labelled usage frame. An IDE agent backend
//      reached through a forward-proxy route has no recognisable envelope
//      and reports its counts as a FLAT token object on its own
//      `event: token_usage` frame — no `usage` wrapper. Read there, and
//      only there.
//   2. OPAQUE stream, unlabelled frame. The same flat shape on a frame the
//      server did not name a usage report mints nothing: an opaque stream
//      offers no envelope to authenticate token-shaped fields against.
//   3. Detected chat envelope, buffered. The nested OpenAI details
//      (`prompt_tokens_details.cached_tokens`,
//      `completion_tokens_details.reasoning_tokens`) reach the event, and
//      the caller's `model` alias attributes the row.
//
// A second spec drives every LLM protocol a route identifies — Anthropic
// Messages (buffered and streamed), OpenAI Responses, a streamed OpenAI
// Chat, embeddings, image generation — and requires each to be metered the
// way the typed endpoint for that protocol meters it: the cache counters in
// that protocol's own accounting (Anthropic's BESIDE the prompt, OpenAI's
// INSIDE it), a cache-inclusive access-log total, and one request in the
// LLM request tier beside its `aibp_llm_*` token families. The opaque agent
// stream stays out of the LLM tier.
//
// Asserted through a real `datadog` exporter, because that sink serialises
// the WHOLE `UsageEvent` — the OTLP span builder is an explicit allowlist
// that carries only the input/output pair, so it cannot see the dimensions
// under test.

const CALLER_PLAINTEXT = "sk-ptr-usage-dims-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const CREDENTIAL_REF = "ptrdims";
const DD_API_KEY = "dd-ptr-usage-dims-key";
const INTAKE_PATH = "/api/v2/logs";

interface MockDatadog {
  site: string;
  logs: Record<string, unknown>[];
  close(): Promise<void>;
}

/** Mock Datadog Logs intake: collects every delivered log object. */
async function startMockDatadog(): Promise<MockDatadog> {
  const logs: Record<string, unknown>[] = [];
  const server: Server = createServer(
    (req: IncomingMessage, res: import("node:http").ServerResponse) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const path = (req.url ?? "").split("?")[0];
        if (req.method === "POST" && path === INTAKE_PATH) {
          try {
            const parsed: unknown = JSON.parse(
              gunzipSync(Buffer.concat(chunks)).toString("utf8"),
            );
            if (Array.isArray(parsed)) {
              for (const entry of parsed) {
                if (entry && typeof entry === "object") {
                  logs.push(entry as Record<string, unknown>);
                }
              }
            }
          } catch {
            // A body we cannot decode leaves `logs` short, so the poll
            // below times out loudly instead of passing on nothing.
          }
        }
        res.statusCode = 202;
        res.end();
      });
    },
  );
  const port = await pickFreePort();
  await new Promise<void>((resolve) =>
    server.listen(port, "127.0.0.1", resolve),
  );
  return {
    site: `127.0.0.1:${port}`,
    logs,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}

describe("passthrough-route usage event: token dimensions and the caller's wait", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let dd: MockDatadog | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  // The agent-backend report captured from a real forward-proxied IDE: a
  // flat token object on the server's own `token_usage` event. Its total is
  // prompt + completion, so the prompt is the WHOLE input and the cache read
  // (96% of it) is a part of it, not an addition to it.
  // The upstream holds the first frame this long, then spaces the
  // remaining four out — so the whole stream runs far longer than the wait
  // the caller actually experienced.
  const FIRST_FRAME_MS = 120;
  const TAIL_STEP_MS = 400;

  const AGENT_USAGE = {
    prompt_tokens: 14603,
    completion_tokens: 8,
    total_tokens: 14611,
    cache_creation_input_tokens: 0,
    cache_read_input_tokens: 14272,
    reasoning_tokens: 8,
  };

  // Anthropic Messages usage: the cache counters sit BESIDE `input_tokens`.
  const ANTHROPIC_USAGE = {
    input_tokens: 12,
    output_tokens: 7,
    cache_creation_input_tokens: 300,
    cache_read_input_tokens: 1200,
    cache_creation: { ephemeral_5m_input_tokens: 100, ephemeral_1h_input_tokens: 200 },
  };
  const ANTHROPIC_TOTAL_INPUT =
    ANTHROPIC_USAGE.input_tokens +
    ANTHROPIC_USAGE.cache_creation_input_tokens +
    ANTHROPIC_USAGE.cache_read_input_tokens;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    dd = await startMockDatadog();
    app = await spawnApp({
      // The access-log line is written at `info`.
      logLevel: "info",
      extraEnv: {
        [`DD_CRED_${CREDENTIAL_REF.toUpperCase()}_API_KEY`]: DD_API_KEY,
      },
    });
    seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.createObservabilityExporter({
      name: "ptr-dims-datadog",
      enabled: true,
