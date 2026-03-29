import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a caller may hand the gateway its own request id and the gateway
// uses THAT id everywhere (AIBP-Cloud#1288).
//
// The point of the feature is that one id spans systems: the caller's
// business logs already carry it, so the response header, the telemetry
// the operator searches /logs by, and the id the provider sees must all be
// the same value. Before this, the gateway minted a fresh UUID per request
// and the caller had to maintain a second mapping to find anything.
//
// The industry baseline is the same shape: LiteLLM reads its own
// `x-litellm-call-id` off the request and only generates one when absent;
// Portkey and Kong's correlation-id plugin behave the same way for their
// own headers. Like LiteLLM we honour only OUR namespaced header by
// default — `x-request-id` is opt-in precisely because everything in front
// of a gateway stamps it.
//
// Asserted at every place the id surfaces, since they are populated by
// different code: the response headers, the upstream request, the usage
// telemetry (via a mock OTLP receiver, where the per-attempt spans also
// prove retry/failover share one id), and the pre-dispatch rejection path
// that never reaches a handler at all.

const CALLER_PLAINTEXT = "sk-client-reqid-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

interface OtlpReceiver {
  url: string;
  spans: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spans: Array<Record<string, string>> = [];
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
              spans.push(attrs);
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
  await new Promise<void>((resolve) =>
    server.listen(port, "127.0.0.1", resolve),
  );
  return {
    url: `http://127.0.0.1:${port}/v1/traces`,
    spans,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

async function waitForSpans(
  recv: OtlpReceiver,
  requestId: string,
  count: number,
  timeoutMs = 15_000,
): Promise<Array<Record<string, string>>> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    // Attempt carriers only: since AIBP-Cloud#1279 the export also ships
    // the trace's structural SERVER / logical spans, which share
    // `aibp.request_id` but carry no per-attempt usage attributes.
    const hits = recv.spans.filter(
      (a) =>
        a["aibp.request_id"] === requestId &&
        a["aibp.attempt_index"] !== undefined,
    );
    if (hits.length >= count) return hits;
    if (Date.now() >= deadline) {
      throw new Error(
        `expected ${count} usage span(s) for request_id=${requestId}, saw ${hits.length}`,
      );
    }
    await new Promise((r) => setTimeout(r, 50));
  }
}

const OK_BODY = {
  id: "cmpl-client-reqid",
  object: "chat.completion",
  created: 1,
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

describe("client-supplied request id (AIBP-Cloud#1288)", () => {
