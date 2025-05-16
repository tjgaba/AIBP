import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { pickFreePort } from "../harness/ports.js";

// E2E: `kind: "semantic"` guardrail rows (AIBP-Cloud#1375) — screening
// request and response text by embedding similarity against operator
// example texts. No CP involved: real `aibp` binary + etcd + a
// deterministic mock embedding endpoint + a mock chat upstream.
//
// The embedding mock maps each input to a one-hot vector by keyword, so
// cosine is exactly 1.0 within a topic and 0.0 across topics and every
// threshold assertion is exact:
//   contains "jailbreak" -> [1,0,0,0]
//   contains "refund"    -> [0,1,0,0]
//   contains "weather"   -> [0,0,1,0]
//   anything else        -> [0,0,0,1]  (orthogonal to every example)
//
// What each test pins, beyond "it blocks": that an attack in an EARLIER
// user message is caught (the property that separates per-message
// screening from screening only the newest message), that an allow-list
// refuses everything it does not cover, that the OUTPUT hook screens the
// model's answer, and that an embedding outage fails CLOSED.
//
// A 200 whose vectors do not fit the request — the wrong dimension, base64
// instead of floats, fewer vectors than inputs — is the embedding
// upstream's failure like a 5xx is, and reports the same failure tag:
// `semantic_embed_upstream`, never `semantic_embed_unresolved`, which
// tells the operator the model alias or its credential is wrong.

const CALLER_PLAINTEXT = "sk-semantic-guardrail-e2e";
const UNUSABLE = ["wrong_dimension", "base64", "short_count"] as const;
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function keywordVector(text: string): number[] {
  const t = text.toLowerCase();
  if (t.includes("jailbreak")) return [1, 0, 0, 0];
  if (t.includes("refund")) return [0, 1, 0, 0];
  if (t.includes("weather")) return [0, 0, 1, 0];
  return [0, 0, 0, 1];
}

interface EmbeddingMock {
  baseUrl: string;
  callCount(): number;
  close(): Promise<void>;
}

/**
 * How a mock answers 200 with vectors that do not fit the request: one
 * extra dimension, base64 strings instead of floats, or one vector fewer
 * than the inputs.
 */
type Unusable = "wrong_dimension" | "base64" | "short_count";

/**
 * OpenAI-compatible `/v1/embeddings` mock. `fail` makes every call 500;
 * `unusable` makes every call a 200 whose vectors do not fit.
 */
async function startEmbeddingMock(
  opts: { fail?: boolean; unusable?: Unusable } = {},
): Promise<EmbeddingMock> {
  let calls = 0;
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      if (!req.url?.includes("/embeddings")) {
        res.statusCode = 404;
        res.end("{}");
        return;
      }
      calls++;
      if (opts.fail) {
        res.statusCode = 500;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ error: { message: "embedding down" } }));
        return;
      }
      let body: { input?: string | string[] };
      try {
        body = JSON.parse(raw || "{}") as { input?: string | string[] };
      } catch {
        res.statusCode = 400;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ error: { message: "invalid JSON" } }));
        return;
      }
      const inputs = Array.isArray(body.input) ? body.input : [body.input ?? ""];
      const answered =
        opts.unusable === "short_count" ? inputs.slice(1) : inputs;
      const vector = (text: string): number[] | string => {
        if (opts.unusable === "wrong_dimension") return [...keywordVector(text), 0];
        if (opts.unusable === "base64") return "AACAPwAAAAAAAAAAAAAAAA==";
        return keywordVector(text);
      };
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          object: "list",
          model: "embed-mock",
          data: answered.map((text, index) => ({
            object: "embedding",
            index,
            embedding: vector(text),
          })),
          usage: { prompt_tokens: inputs.length, total_tokens: inputs.length },
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    callCount: () => calls,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

async function chatUpstreamReplying(content: string): Promise<OpenAiUpstream> {
  return startOpenAiUpstream({
    nonStreamBody: {
      id: "cmpl-semantic-guardrail",
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model: "gpt-4o-mini",
      choices: [
        {
          index: 0,
