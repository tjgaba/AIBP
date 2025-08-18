import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: /v1/embeddings native provider translation (#723,
// AIBP-Cloud#873 §⑤ "跨厂商 embeddings"). Pre-#723 only OpenAI-shaped
// upstreams worked — a Vertex/Gemini or Bedrock Model on /v1/embeddings
// returned 501. These cases drive the real `aibp` binary through the
// OpenAI SDK and pin the provider-native upstream wire:
//
//   1. Vertex/Gemini: google-publisher `:predict` with the
//      `instances[{content}]` body and OAuth bearer; per-prediction
//      `statistics.token_count` sums into OpenAI-shape usage.
//   2. Bedrock Titan: one SigV4-signed InvokeModel per input text
//      (`{"inputText": …}`), vectors reassembled in input order.

const CALLER_PLAINTEXT = "sk-nembed-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface RecordingUpstream {
  baseUrl: string;
  received: { method: string; path: string; body: string; headers: Record<string, string> }[];
  close(): Promise<void>;
}

async function startJsonUpstream(
  reply: (path: string, body: string) => unknown,
): Promise<RecordingUpstream> {
  const received: RecordingUpstream["received"] = [];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      const path = (req.url ?? "/").split("?")[0];
      received.push({
        method: req.method ?? "GET",
        path,
        body,
        headers: Object.fromEntries(
          Object.entries(req.headers).map(([k, v]) => [
            k,
            Array.isArray(v) ? v.join(",") : (v ?? ""),
          ]),
        ),
      });
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify(reply(path, body)));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((e) => (e ? reject(e) : resolve())),
      ),
  };
}

describe("native-provider embeddings e2e (#723)", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: RecordingUpstream[] = [];
