import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  waitConfigPropagation,
  type A2aUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";
import { STREAM_ANSWER } from "../harness/upstream-a2a.js";

// E2E for AIBP-Cloud#1215: protocol-level observability for the A2A gateway.
//
// The contract pinned here is what an operator can answer AFTER a call is
// over. Before this, an A2A call left "someone reached agent X with method Y"
// and nothing else: no task, no context, no outcome — and it was exported to
// a trace backend encoded as a chat completion, indistinguishable from a model
// inference.
//
// Observed through a real `otlp_http` exporter rather than through the
// gateway's internals, because the span a trace backend receives IS the
// user-visible surface: if the attributes are not on the wire, the feature
// does not exist however well the internals are populated.
const KEY = "sk-a2a-telemetry-e2e";
const sha256 = (value: string) => createHash("sha256").update(value).digest("hex");

/** How long to allow for the exporter's batch to reach the receiver. */
const EXPORT_TIMEOUT_MS = 20_000;

describe("a2a protocol telemetry e2e (AIBP-Cloud#1215)", () => {
  let app: SpawnedApp | undefined;
  // Two stubs, each answering in the shape its version actually defines: 1.0
  // wraps the Task in the response's payload oneof, 0.3 puts it flat under
  // `result`. One stub for both would leave the default version's real
  // response shape untested.
  let upstream10: A2aUpstream | undefined;
  let upstream03: A2aUpstream | undefined;
  let otlp: MockOtlp | undefined;
  let otlpFull: MockOtlp | undefined;
  let etcdReachable = false;

  const call = async (agent: string, body: unknown) => {
    const res = await fetch(`${app!.proxyUrl}/a2a/${agent}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${KEY}`,
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    // Drain so a streamed call reaches its end before the assertions run.
    await res.text();
    return res.status;
  };

  /** Wait for a span the predicate accepts, and return it. */
  const awaitSpan = async (
    matches: (span: { name: string; attributes: Record<string, unknown> }) => boolean,
  ) => {
    const deadline = Date.now() + EXPORT_TIMEOUT_MS;
    while (Date.now() < deadline) {
      const found = otlp!.spans.find(matches);
      if (found) return found;
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
    throw new Error(
      `no matching span exported within ${EXPORT_TIMEOUT_MS}ms; saw: ${JSON.stringify(
        otlp!.spans.map((s) => s.name),
      )}; unparseable export bodies: ${JSON.stringify(otlp!.parseFailures)}`,
    );
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    otlp = await startMockOtlp();
    otlpFull = await startMockOtlp();
    upstream10 = await startA2aUpstream({
      cardMount: "origin",
      wireShape: "1.0",
      streamAnswer: true,
    });
    upstream03 = await startA2aUpstream({
      cardMount: "origin",
      wireShape: "0.3",
      streamAnswer: true,
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.createObservabilityExporter({
      name: "a2a-telemetry-otlp",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlp.url,
    });
    // A second exporter that opts into content. Both receive every event, so
    // the pair is what proves capture is opt-in rather than merely present:
    // the words must reach this one and no other.
    await seed.createObservabilityExporter({
      name: "a2a-telemetry-otlp-full",
      enabled: true,
      kind: "otlp_http",
      endpoint: otlpFull.url,
      content_mode: "full",
    });
    // One agent per wire version, each against the stub that speaks it. Both
    // run the same operations, so what has to come out the same (the canonical
    // operation) and what has to differ (the announced version) are both
    // visible.
    for (const [name, version, agent] of [
      ["invoices", "1.0", upstream10],
      ["legacy", "0.3", upstream03],
