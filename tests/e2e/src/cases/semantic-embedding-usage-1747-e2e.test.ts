import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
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
import { pickFreePort } from "../harness/ports.js";

// AIBP-Cloud#1747: semantic route selection, semantic cache lookups, and
// semantic guardrails all dispatch embeddings the caller did not ask for.
// They must remain CHILD work on the one real parent UsageEvent: count and
// token/latency visibility without changing the chat model's cost, token, or
// attempt attribution. This runs a real aibp DP + etcd and reads the
// metadata-only SLS export it emits; only the two upstream protocols are
// deterministic local endpoints.

const CALLER_PLAINTEXT = "sk-semantic-embedding-usage-1747";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "semantic-embedding-usage-1747";
const EMBEDDING_DELAY_MS = 20;
// The cancellation case must leave the bridge pending long enough for the
// client to disconnect after the real DP has dispatched it.
const CANCELLED_EMBEDDING_DELAY_MS = 30_000;

const EMBED_MODEL = "seu-1747-embed";
const ROUTER_MODEL = "seu-1747-router";
const ROUTE_TARGET = "seu-1747-route-target";
const ROUTE_DEFAULT = "seu-1747-route-default";
const STREAM_ROUTER_MODEL = "seu-1747-router-stream";
const STREAM_ROUTE_TARGET = "seu-1747-route-target-stream";
const GUARDRAIL_MODEL = "seu-1747-guardrail-chat";
const GUARDRAIL_OVERFLOW_MODEL = "seu-1747-guardrail-overflow-chat";
const CACHE_MODEL = "seu-1747-cache-chat";
const UNAVAILABLE_USAGE_EMBED_MODEL = "seu-1747-embed-usage-unavailable";
const UNAVAILABLE_USAGE_ROUTER_MODEL = "seu-1747-router-usage-unavailable";
const UNAVAILABLE_USAGE_UPSTREAM_MODEL = "embedding-usage-unavailable-mock";
const FAILED_USAGE_EMBED_MODEL = "seu-1747-embed-usage-failed";
const FAILED_USAGE_ROUTER_MODEL = "seu-1747-router-usage-failed";
const FALLBACK_USAGE_ROUTER_MODEL = "seu-1747-router-usage-fallback";
const FAILED_USAGE_UPSTREAM_MODEL = "embedding-usage-failed-mock";
const CANCELLED_EMBED_MODEL = "seu-1747-embed-cancelled";
const CANCELLED_ROUTER_MODEL = "seu-1747-router-cancelled";
const CANCELLED_USAGE_UPSTREAM_MODEL = "embedding-usage-cancelled-mock";
const OUTPUT_GUARDRAIL_ROUTER_MODEL = "seu-1747-output-guardrail-router";
const OUTPUT_GUARDRAIL_TARGET = "seu-1747-output-guardrail-target";
const GUARDRAIL_OVERFLOW_COUNT = 33;

const ROUTE_EXAMPLE = "route-topic prototype";
const OUTPUT_ROUTE_EXAMPLE = "output-route-topic prototype";
// Keep the streaming router's prototype distinct from the buffered router's.
// Semantic prototype embeddings are cached across requests, and sharing this
// value would turn the second scenario into a one-input call depending on test
// order rather than proving its own two-input bridge usage.
const STREAM_ROUTE_EXAMPLE = "stream-route-topic prototype";
const ROUTE_PROMPT = "route-topic caller question";
const OUTPUT_ROUTE_PROMPT = "output-route-topic caller question";
const STREAM_RESPONSE_TEXT = "streamed semantic route answer";
const STREAM_USAGE = {
  prompt_tokens: 13,
  completion_tokens: 5,
  total_tokens: 18,
};
const STREAM_EVENTS = [
  JSON.stringify({
    id: "cmpl-semantic-embedding-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "cmpl-semantic-embedding-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { content: STREAM_RESPONSE_TEXT }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "cmpl-semantic-embedding-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
  }),
  JSON.stringify({
    id: "cmpl-semantic-embedding-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [],
    usage: STREAM_USAGE,
  }),
  "[DONE]",
];
const GUARDRAIL_EXAMPLES = [
  "guardrail-prototype-first",
  "guardrail-prototype-second",
];
const OUTPUT_GUARDRAIL_EXAMPLES = ["output-guardrail-prototype"];
const GUARDRAIL_PROMPT = "guardrail-candidate-allowed";
const GUARDRAIL_OVERFLOW_PROMPT = "guardrail-prototype-overflow-candidate";
const GUARDRAIL_OVERFLOW_PROTOTYPES = Array.from(
  { length: GUARDRAIL_OVERFLOW_COUNT },
  (_, index) => `guardrail-prototype-overflow-${index}`,
);
const CACHE_PROMPT = "cache-topic exact-hit";
const SLS_BARRIER_PROMPT = "semantic-embedding-usage-sls-barrier";

function keywordVector(text: string): number[] {
  const lower = text.toLowerCase();
  if (lower.includes("route-topic")) return [1, 0, 0, 0];
  if (lower.includes("guardrail-prototype")) return [0, 1, 0, 0];
  if (lower.includes("guardrail-candidate")) return [0, 0, 1, 0];
  if (lower.includes("cache-topic")) return [0, 0, 0, 1];
  return [0.5, 0.5, 0.5, 0.5];
}

interface EmbeddingMock {
  baseUrl: string;
  callCount(): number;
  callCountFor(model: string): number;
  close(): Promise<void>;
}

/** OpenAI-compatible embedding endpoint with provider-reported usage. */
async function startEmbeddingMock(): Promise<EmbeddingMock> {
  let calls = 0;
  const callsByModel = new Map<string, number>();
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    let raw = "";
    req.on("data", (chunk: Buffer) => (raw += chunk.toString("utf8")));
    req.on("end", () => {
      if (!req.url?.includes("/embeddings")) {
        res.statusCode = 404;
        res.end("{}");
        return;
      }

      let body: { model?: string; input?: string | string[] };
      try {
        body = JSON.parse(raw || "{}") as { model?: string; input?: string | string[] };
      } catch {
        res.statusCode = 400;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ error: { message: "invalid JSON" } }));
        return;
      }

      calls++;
      const upstreamModel = body.model ?? "embedding-usage-mock";
      callsByModel.set(upstreamModel, (callsByModel.get(upstreamModel) ?? 0) + 1);
      if (body.model === FAILED_USAGE_UPSTREAM_MODEL) {
        // Answered after the same delay as a success, so the failed call's
        // `latency_ms` cannot round down to 0 on a fast runner.
        const failTimer = setTimeout(() => {
          if (res.destroyed || res.writableEnded) return;
          res.statusCode = 502;
          res.setHeader("content-type", "application/json");
          res.end(JSON.stringify({ error: { message: "embedding upstream unavailable" } }));
        }, EMBEDDING_DELAY_MS);
        res.once("close", () => clearTimeout(failTimer));
        return;
      }
      const inputs = Array.isArray(body.input) ? body.input : [body.input ?? ""];
      const promptTokens = inputs.length * 10;
      const responseTimer = setTimeout(
        () => {
          if (res.destroyed || res.writableEnded) return;
          res.statusCode = 200;
          res.setHeader("content-type", "application/json");
          res.end(
            JSON.stringify({
              object: "list",
              model: upstreamModel,
              data: inputs.map((text, index) => ({
                object: "embedding",
                index,
                embedding: keywordVector(text),
              })),
              ...(body.model === UNAVAILABLE_USAGE_UPSTREAM_MODEL
                ? {}
                : {
                    usage: {
                      prompt_tokens: promptTokens,
                      total_tokens: promptTokens + 1,
                    },
                  }),
            }),
          );
        },
        body.model === CANCELLED_USAGE_UPSTREAM_MODEL
          ? CANCELLED_EMBEDDING_DELAY_MS
          : EMBEDDING_DELAY_MS,
      );
      // A cancelled DP bridge closes this response before the intentionally
      // slow timer fires. Clearing it keeps a failed test from pinning its
      // Node fixture for the full delay during teardown.
      res.once("close", () => clearTimeout(responseTimer));
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    callCount: () => calls,
    callCountFor: (model) => callsByModel.get(model) ?? 0,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

interface ChatResponse {
  status: number;
  requestId: string;
  cache: string | null;
  cacheLayer: string | null;
  route: string | null;
  servedBy: string | null;
}

interface GatewayEmbeddingCall {
  count: number;
  purpose: "semantic_route" | "semantic_cache" | "guardrail";
  embedding_model_id: string;
  prompt_tokens: number;
  total_tokens: number;
  usage_source: "reported" | "unavailable";
  latency_ms: number;
  outcome: "succeeded" | "failed";
}

const rowsForRequest = (sls: MockSls, requestId: string) =>
  slsLogsFor(sls, LOGSTORE).filter((row) => row.get("request_id") === requestId);

function embeddingCalls(row: Map<string, string>): GatewayEmbeddingCall[] {
  const raw = row.get("gateway_embedding_calls");
  expect(raw, `usage row carried no embedding audit: ${[...row.keys()].join(",")}`).toBeDefined();
  return JSON.parse(raw!) as GatewayEmbeddingCall[];
}

function expectSucceededCall(
  call: GatewayEmbeddingCall,
  purpose: GatewayEmbeddingCall["purpose"],
  embeddingModelID: string,
  promptTokens: number,
): void {
  expect(call.count).toBe(1);
  expect(call.purpose).toBe(purpose);
  expect(call.embedding_model_id).toBe(embeddingModelID);
  // These are exactly the response's provider-reported values, not a local
  // estimate: the mock returns 10 tokens per input and total = prompt + 1.
  expect(call.prompt_tokens).toBe(promptTokens);
  expect(call.total_tokens).toBe(promptTokens + 1);
  expect(call.usage_source).toBe("reported");
  // The endpoint delays every response, making this assert a real duration
  // rather than merely a field's existence.
  expect(call.latency_ms).toBeGreaterThan(0);
  expect(call.outcome).toBe("succeeded");
}

function expectUnchangedParentUsage(row: Map<string, string>): void {
  // The chat upstream's own usage remains the parent usage. The embedding
  // model must not inflate its token totals or the cost field in Phase 1.
  expect(row.get("prompt_tokens")).toBe("11");
  expect(row.get("completion_tokens")).toBe("7");
  expect(row.get("total_tokens")).toBe("18");
  expect(Number(row.get("cost_usd"))).toBe(0);
}

describe("gateway-initiated embedding usage on the real parent event (#1747)", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let embed: EmbeddingMock | undefined;
  let upstream: OpenAiUpstream | undefined;
