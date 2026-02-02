import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (#655): the DP emits one UsageEvent per upstream attempt — the
// initial try, each retry, and each fallback — all sharing the request's
// `request_id` (the trace/group key). A Model Group whose primary fails
// and secondary succeeds must therefore emit TWO telemetry records: a
// failed `initial` attempt on the primary and a successful `fallback`
// attempt on the secondary.
//
// Usage telemetry has no cp-api receiver in DP e2e, so we observe the
// emitted field VALUES through the per-env OTLP/HTTP fan-out: register a
// mock OTLP receiver as an `observability_exporter`, drive one failover
// request, and assert two spans carrying the per-attempt attributes
// (`aibp.attempt_index` / `aibp.attempt_kind` / `aibp.attempt_model`
// / `aibp.error_class`) share the same `aibp.request_id`.

const CALLER_PLAINTEXT = "sk-per-attempt-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface OtlpReceiver {
  url: string;
  /** All span attribute maps recorded across every posted batch. */
  spanAttrs: Array<Record<string, string>>;
  /**
   * Same spans, plus the emitted `latency_ms`. The sink derives a span's
   * start from `occurred_at - latency_ms`, so `end - start` recovers the
   * UsageEvent's `latency_ms` exactly (`occurred_at`'s own
   * precision cancels out in the subtraction).
   */
  spans: Array<{ attrs: Record<string, string>; latencyMs: number }>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spanAttrs: Array<Record<string, string>> = [];
  const spans: Array<{ attrs: Record<string, string>; latencyMs: number }> = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      try {
        const body = JSON.parse(raw);
        for (const rs of body.resourceSpans ?? []) {
          for (const ss of rs.scopeSpans ?? []) {
            for (const span of ss.spans ?? []) {
              const attrs: Record<string, string> = {};
              for (const a of span.attributes ?? []) {
                const v = a.value ?? {};
                attrs[a.key] =
                  v.stringValue ?? String(v.intValue ?? v.boolValue ?? "");
              }
              spanAttrs.push(attrs);
              const latencyMs = Number(
                (BigInt(span.endTimeUnixNano ?? 0) -
                  BigInt(span.startTimeUnixNano ?? 0)) /
                  1_000_000n,
              );
              spans.push({ attrs, latencyMs });
            }
          }
        }
      } catch {
        // ignore malformed bodies — assertions fail on missing spans
      }
      res.statusCode = 200;
      res.end("{}");
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}/v1/traces`,
    spanAttrs,
    spans,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

async function waitForAttempts(
  recv: OtlpReceiver,
  requestId: string,
  count: number,
  timeoutMs = 10_000,
): Promise<Array<Record<string, string>>> {
  const deadline = Date.now() + timeoutMs;
  // Attempt carriers only: since AIBP-Cloud#1279 the export also ships
  // the structural SERVER / logical spans of the trace hierarchy, which
  // share `aibp.request_id` but carry no per-attempt attributes.
  const matching = () =>
    recv.spanAttrs.filter(
      (a) =>
        a["aibp.request_id"] === requestId &&
        a["aibp.attempt_index"] !== undefined,
    );
  while (Date.now() < deadline) {
    const hits = matching();
    if (hits.length >= count) return hits;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(
    `expected ${count} attempt spans for request_id=${requestId}, ` +
      `saw ${matching().length}`,
  );
}

/** Like `waitForAttempts`, but keeps each span's recovered `latency_ms`. */
async function waitForAttemptSpans(
  recv: OtlpReceiver,
  requestId: string,
  count: number,
  timeoutMs = 10_000,
): Promise<Array<{ attrs: Record<string, string>; latencyMs: number }>> {
  const deadline = Date.now() + timeoutMs;
  // Attempt carriers only — see `waitForAttempts`.
  const matching = () =>
    recv.spans.filter(
      (s) =>
        s.attrs["aibp.request_id"] === requestId &&
        s.attrs["aibp.attempt_index"] !== undefined,
    );
  while (Date.now() < deadline) {
    const hits = matching();
    if (hits.length >= count) {
      return hits.sort(
        (a, b) =>
          Number(a.attrs["aibp.attempt_index"]) -
          Number(b.attrs["aibp.attempt_index"]),
      );
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(
    `expected ${count} attempt spans for request_id=${requestId}, ` +
      `saw ${matching().length}`,
  );
}

describe("per-attempt telemetry e2e (#655): one UsageEvent per upstream attempt", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let otlp: OtlpReceiver | undefined;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(etcd, app.etcdPrefix);
    otlp = await startOtlpReceiver();
    await seed.createObservabilityExporter({
      name: "per-attempt-otlp",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

