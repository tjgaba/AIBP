import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { pickFreePort } from "../harness/ports.js";

// E2E: semantic cache (AIBP-Cloud#558). A CachePolicy carrying a
// `semantic` block serves an exact-fingerprint (L1) hit first and, on an
// L1 miss, embeds the request and serves the nearest stored entry at or
// above the policy's cosine threshold (L2). Real `aibp` binary + etcd +
// mock chat upstreams + a deterministic mock embedding endpoint; no CP.
//
// The embedding mock maps input text to fixed 12-dim vectors by keyword,
// so similarity is fully deterministic. Each test owns an orthogonal
// axis (entries persist across tests within a policy+scope partition,
// so unrelated tests must never share a vector):
//   "topic-a-near" -> 0.9*topic-a + spill   (cos 0.9 vs topic-a)
//   "topic-c-near" -> 0.9*topic-c + spill   (same pair on another axis)
//   "topic-a" / "topic-b" / "topic-c" / "no-store" / "refresh" /
//   "purge" / "params-x" / "scope-x" / default -> one distinct axis each
//
// Observable contract under test (headers are the wire surface):
//   x-aibp-cache: hit | miss | bypass
//   x-aibp-cache-layer: exact | semantic   (hits only)
//   x-aibp-cache-similarity: <float>       (semantic hits only)

const CALLER_PLAINTEXT = "sk-semcache-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const OTHER_CALLER_PLAINTEXT = "sk-semcache-other";
const OTHER_CALLER_KEY_HASH = createHash("sha256")
  .update(OTHER_CALLER_PLAINTEXT)
  .digest("hex");

const DIMS = 12;

function axis(i: number, weight = 1): number[] {
  const v = new Array<number>(DIMS).fill(0);
  v[i] = weight;
  return v;
}

function keywordVector(text: string): number[] {
  const t = text.toLowerCase();
  const spill = Math.sqrt(0.19); // makes the *-near vectors unit-length
  // Longest keyword first: "topic-a-near" contains "topic-a".
  if (t.includes("topic-a-near")) {
    const v = axis(0, 0.9);
    v[4] = spill;
    return v;
  }
  if (t.includes("topic-a")) return axis(0);
  if (t.includes("topic-b")) return axis(1);
  if (t.includes("topic-c-near")) {
    const v = axis(2, 0.9);
    v[4] = spill;
    return v;
  }
  if (t.includes("topic-c")) return axis(2);
  if (t.includes("no-store")) return axis(5);
  if (t.includes("refresh")) return axis(6);
  if (t.includes("purge")) return axis(7);
  if (t.includes("params-x")) return axis(8);
  if (t.includes("scope-x")) return axis(9);
  return axis(3);
}

interface EmbeddingMock {
  baseUrl: string;
  callCount(): number;
  close(): Promise<void>;
}

async function startEmbeddingMock(
  opts: { fail?: boolean } = {},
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
        res.end(
          JSON.stringify({ error: { message: "embedding upstream down" } }),
        );
        return;
      }
      const body = JSON.parse(raw || "{}") as { input?: string | string[] };
      const inputs = Array.isArray(body.input)
        ? body.input
        : [body.input ?? ""];
      const data = inputs.map((text, index) => ({
        object: "embedding",
        index,
        embedding: keywordVector(text),
      }));
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          object: "list",
          model: "embed-mock",
          data,
          usage: { prompt_tokens: inputs.length, total_tokens: inputs.length },
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) =>
    server.listen(port, "127.0.0.1", resolve),
  );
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

interface CountingUpstream {
  baseUrl: string;
  callCount(): number;
  close(): Promise<void>;
}

/**
 * A chat upstream whose reply body CHANGES on every call
 * (`reply-1`, `reply-2`, …). Refresh contracts need this: with a
 * fixed-body mock, "the entry was re-stored" and "the old entry
 * survived" are indistinguishable.
 */
async function countingChatUpstream(): Promise<CountingUpstream> {
