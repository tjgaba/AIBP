import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { connect } from "node:net";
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

// E2E: semantic cache on the SHARED redis backend (AIBP-Cloud#558,
// follow-up to the in-process store). Two DP replicas of one
// environment (same etcd prefix) share one vector-capable Redis: an
// entry stored by replica A must serve replica B both exactly AND
// semantically, and a purge must invalidate across replicas.
//
// Capability-conditional: the vector suite runs iff AIBP_E2E_REDIS
// speaks the vector-search command family (redis:8+ — what CI
// provisions); the degradation suite runs iff it does NOT (a plain
// redis 6/7), pinning that `semantic` on a backend=redis policy then
// stays exact-only without failing traffic. Each suite skips honestly
// when its capability precondition doesn't hold.

const REDIS_URL = process.env.AIBP_E2E_REDIS ?? "redis://127.0.0.1:6379";

const CALLER_PLAINTEXT = "sk-semredis-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** RESP-level probe: does the server speak FT.* (vector search)?
 *  `null` = server unreachable (both suites skip). */
async function redisVectorSupport(url: string): Promise<boolean | null> {
  // Plaintext RESP probe: a rediss:// target cannot be probed this way
  // — that is "unknown", not "unsupported", so both suites skip
  // honestly rather than mislabeling a TLS server as vector-less.
  if (/^rediss:\/\//.test(url)) return null;
  const m = /^redis:\/\/(?:[^@/]*@)?([^:/]+)(?::(\d+))?/.exec(url);
  if (!m) return null;
  const host = m[1];
  const port = m[2] ? Number(m[2]) : 6379;
  return new Promise((resolve) => {
    const sock = connect({ host, port }, () => sock.write("FT._LIST\r\n"));
    const done = (v: boolean | null) => {
      sock.destroy();
      resolve(v);
    };
    sock.once("data", (buf) => {
      const head = buf.toString();
      if (head.startsWith("*")) return done(true); // array reply = supported
      // Only an explicit unknown-command error PROVES the capability is
      // absent; anything else (auth required, loading, protocol noise)
      // proves nothing either way.
      if (/^-ERR unknown command/i.test(head)) return done(false);
      done(null);
    });
    sock.once("error", () => done(null));
    sock.setTimeout(1000, () => done(null));
  });
}

function keywordVector(text: string): number[] {
  const t = text.toLowerCase();
  if (t.includes("shared-topic")) return [1, 0, 0, 0];
  if (t.includes("purge-topic")) return [0, 1, 0, 0];
  return [0, 0, 0, 1];
}

interface EmbeddingMock {
  baseUrl: string;
  close(): Promise<void>;
}

async function startEmbeddingMock(): Promise<EmbeddingMock> {
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const body = JSON.parse(raw || "{}") as { input?: string | string[] };
      const inputs = Array.isArray(body.input)
        ? body.input
        : [body.input ?? ""];
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          object: "list",
          model: "embed-mock",
          data: inputs.map((text, index) => ({
            object: "embedding",
            index,
            embedding: keywordVector(text),
          })),
          usage: { prompt_tokens: inputs.length, total_tokens: inputs.length },
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) =>
    server.listen(port, "127.0.0.1", resolve),
