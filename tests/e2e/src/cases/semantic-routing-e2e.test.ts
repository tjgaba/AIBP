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

// E2E: semantic routing (#641). A request to a `semantic` virtual model
// embeds the latest user message, scores it against each route's example
// embeddings, and dispatches to the best route's target — or to `default`
// when none clears its threshold. No CP involved: real `aibp` binary +
// etcd + a deterministic local OpenAI-compatible embedding upstream + local
// chat upstreams.
//
// The local embedding upstream maps each input string to a one-hot vector
// by keyword, so routing decisions are fully deterministic and asserted:
//   contains "contract"/"legal"/"nda" -> [0,0,1,0]  (legal route)
//   contains "python"/"code"          -> [0,1,0,0]  (code route)
//   contains "translate"              -> [1,0,0,0]  (translate route)
//   anything else                     -> [0,0,0,1]  (orthogonal -> default)
// A route example sharing a keyword with the prompt yields cosine 1.0;
// an unrelated prompt yields cosine 0 against every example -> default.

const CALLER_PLAINTEXT = "sk-semantic-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const COLD_ROUTER = "cold-batch-router";
const COLD_FIRST_PROMPT = "please review this contract in the cold batch";
const COLD_LATER_PROMPT = "please review this NDA after the batch is warm";
const COLD_LEGAL_EXAMPLE = "analyze a contract for legal risk";
const COLD_CODE_EXAMPLE = "write a Python code review";
const COLD_TRANSLATE_EXAMPLE = "translate this document";

function keywordVector(text: string): number[] {
  const t = text.toLowerCase();
  if (t.includes("translate")) return [1, 0, 0, 0];
  if (t.includes("python") || t.includes("code")) return [0, 1, 0, 0];
  if (t.includes("contract") || t.includes("legal") || t.includes("nda"))
    return [0, 0, 1, 0];
  return [0, 0, 0, 1];
}

interface EmbeddingMock {
  baseUrl: string;
  receivedInputs(): string[][];
  close(): Promise<void>;
}

/**
 * A minimal local OpenAI-compatible `/v1/embeddings` upstream that returns a
 * deterministic keyword vector per input. When `fail` is set, every
 * embeddings call returns 500 (to exercise `on_embedding_failure`).
 */
async function startEmbeddingMock(opts: { fail?: boolean } = {}): Promise<EmbeddingMock> {
  const receivedInputs: string[][] = [];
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
      if (opts.fail) {
        res.statusCode = 500;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ error: { message: "embedding upstream down" } }));
        return;
      }
      let body: { input?: string | string[] };
      try {
        body = JSON.parse(raw || "{}") as { input?: string | string[] };
      } catch {
        res.statusCode = 400;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ error: { message: "invalid JSON payload" } }));
        return;
      }
      const inputs = Array.isArray(body.input)
        ? body.input
        : [body.input ?? ""];
      receivedInputs.push([...inputs]);
      const data = inputs.map((text, index) => ({
