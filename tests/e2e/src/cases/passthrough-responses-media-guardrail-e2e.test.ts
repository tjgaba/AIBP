import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (AIBP-Cloud#1262): a detected Responses passthrough may relay image
// bytes verbatim, but it must not copy them to an external output guardrail.
// This starts the real AIBP binary and etcd plus two real local HTTP peers:
// the passthrough upstream and an OpenAI Moderation-compatible guardrail
// endpoint. The latter records the body AIBP actually sends it.

const CALLER = "sk-passthrough-responses-media";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const BUFFERED_MEDIA = "buffered-media-sentinel-not-for-guardrail";
const BUFFERED_VISIBLE = "buffered-visible-text-for-guardrail";
const STREAM_MEDIA = "stream-media-sentinel-not-for-guardrail";
const STREAM_VISIBLE = "stream-visible-text-for-guardrail";

interface ModerationSink {
  baseUrl: string;
  inputs: string[];
  close(): Promise<void>;
}

async function startModerationSink(): Promise<ModerationSink> {
  const inputs: string[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (chunk: Buffer) => (raw += chunk.toString("utf8")));
    req.on("end", () => {
      try {
        const body = JSON.parse(raw) as { input?: unknown };
        if (typeof body.input === "string") inputs.push(body.input);
      } catch {
        // The test asserts only requests that follow the moderation wire
        // contract. A malformed request still receives a well-formed answer
        // so the gateway's own failure path remains observable in CI.
      }
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ results: [{ flagged: false }] }));
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", resolve);
  });
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    inputs,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
