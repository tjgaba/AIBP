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

// E2E: the debug response headers on /v1/chat/completions are opt-in
// (AIBP-Cloud#1917). A caller of a model group must not learn from the
// response which model behind the group answered, so by default none of
// `x-aibp-call-id`, `x-aibp-served-by`, `x-aibp-route`, `x-aibp-cache`,
// `x-aibp-cache-layer`, `x-aibp-cache-similarity` is sent. With
// `proxy.expose_debug_headers: true` they are sent as before. The
// correlation id and the server token are not debug headers and are sent
// either way.

const CALLER_PLAINTEXT = "sk-debug-headers-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const DEBUG_HEADERS = [
  "x-aibp-call-id",
  "x-aibp-served-by",
  "x-aibp-route",
  "x-aibp-cache",
  "x-aibp-cache-layer",
  "x-aibp-cache-similarity",
];

// "contract" prompts embed onto the legal route's example; anything else
// is orthogonal to it.
async function startEmbeddingMock(): Promise<{ baseUrl: string; close(): Promise<void> }> {
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const body = JSON.parse(raw || "{}") as { input?: string | string[] };
      const inputs = Array.isArray(body.input) ? body.input : [body.input ?? ""];
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          object: "list",
          model: "embed-mock",
          data: inputs.map((text, index) => ({
            object: "embedding",
            index,
            embedding: text.toLowerCase().includes("contract") ? [1, 0] : [0, 1],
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
    close: () => new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

describe.each([
  { expose: undefined, label: "default config" },
  { expose: true, label: "proxy.expose_debug_headers: true" },
])("debug response headers ($label)", ({ expose }) => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let embed: Awaited<ReturnType<typeof startEmbeddingMock>> | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

