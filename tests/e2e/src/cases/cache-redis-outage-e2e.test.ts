import { createHash, randomUUID } from "node:crypto";
import { createServer as createHttpServer, type Server as HttpServer } from "node:http";
import { connect, createServer, type Server, type Socket } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  etcdEndpoint,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { pickFreePort } from "../harness/ports.js";

// E2E: what a Redis outage costs ONE request when the cache is on the
// shared backend.
//
// The cache subsystem holds two connections to the same `cache.redis` —
// exact-KV and vector search — and a single chat request against a
// policy with a `semantic` block touches both twice: exact lookup,
// semantic lookup, exact write, semantic write. Each failure was bounded
// (that is #1147) but each was bounded SEPARATELY, because the cool-off
// belonged to the connection rather than to the subsystem, so the request
// paid the command budget once per operation. Release QA measured 20.0s
// at the default 5s budget against 5.0s for an exact-only policy.
//
// The outage shape is a black hole — the socket stays open and nothing is
// ever answered, which is what a paused container or a dropped-packet
// policy looks like from the client end. A stopped container can answer
// with a refusal instead, and a refusal is the cheap failure: the client
// learns immediately and no budget is spent, so it would not exercise
// this at all.

const ETCD_ENDPOINT = etcdEndpoint();
const REDIS_URL = process.env.AIBP_E2E_REDIS ?? "redis://127.0.0.1:6379";

const CALLER_PLAINTEXT = "sk-cache-outage-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Below the 5s default on purpose: a bound derived from it cannot pass on
// a gateway that ignored the configured budget.
const TIMEOUT_SECS = 3;
// One budget plus room for the mock upstream, the embedding call and
// process scheduling. It has to stay under TWO budgets, which is what the
// defect costs at this setting (measured 4.0s).
const ONE_BUDGET_MS = TIMEOUT_SECS * 1000 + 1_500;

/** Does the server speak FT.* (vector search)? `null` = unreachable.
 *  Without it the semantic half of a policy never wires up and the case
 *  under test cannot occur, so the suite skips honestly. */
async function redisVectorSupport(url: string): Promise<boolean | null> {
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
      if (head.startsWith("*")) return done(true);
      if (/^-ERR unknown command/i.test(head)) return done(false);
      done(null);
    });
    sock.once("error", () => done(null));
    sock.setTimeout(1000, () => done(null));
  });
}

/** A TCP relay in front of Redis that the test can black-hole: after
 *  `blackhole()` the sockets stay open and nothing is forwarded or
 *  answered, ever. */
async function startRedisBlackhole(
  upstreamUrl: string,
  opts: { blackholed?: boolean } = {},
): Promise<{
  url: string;
  blackhole(): void;
  heal(): void;
  close(): Promise<void>;
}> {
  const m = /^redis:\/\/(?:[^@/]*@)?([^:/]+)(?::(\d+))?/.exec(upstreamUrl);
  if (!m) throw new Error(`unparseable redis url: ${upstreamUrl}`);
  const host = m[1];
  const port = m[2] ? Number(m[2]) : 6379;
  let hole = opts.blackholed ?? false;
  const live = new Set<Socket>();
  const server: Server = createServer((client) => {
    live.add(client);
    const upstream = connect({ host, port });
    live.add(upstream);
    client.on("data", (buf) => {
      if (hole) return;
      upstream.write(buf);
    });
    upstream.on("data", (buf) => {
      if (hole) return;
      client.write(buf);
    });
    const bin = () => {
      client.destroy();
      upstream.destroy();
      live.delete(client);
      live.delete(upstream);
    };
    for (const s of [client, upstream]) {
      s.on("error", bin);
      s.on("close", bin);
    }
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const addr = server.address();
  if (typeof addr === "string" || addr === null) throw new Error("no relay port");
  return {
    url: `redis://127.0.0.1:${addr.port}`,
    blackhole: () => {
      hole = true;
    },
    // Forwarding resumes for connections opened from now on; the sockets
    // swallowed mid-handshake are dropped, which is what a Redis coming
    // back up looks like from the client end.
    heal: () => {
      hole = false;
      for (const s of live) s.destroy();
      live.clear();
    },
    close: () =>
      new Promise<void>((resolve, reject) => {
        for (const s of live) s.destroy();
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}

/** Deterministic 4-d embedding so the semantic layer has a real vector
 *  to store and search on. */
function keywordVector(text: string): number[] {
  return text.toLowerCase().includes("alpha") ? [1, 0, 0, 0] : [0, 0, 0, 1];
}

async function startEmbeddingMock(): Promise<{
  baseUrl: string;
  close(): Promise<void>;
}> {
  const server: HttpServer = createHttpServer((req, res) => {
    res.on("error", () => {});
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const body = JSON.parse(raw || "{}") as { input?: string | string[] };
      const inputs = Array.isArray(body.input) ? body.input : [body.input ?? ""];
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
  await new Promise<void>((r) => server.listen(port, "127.0.0.1", r));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve())),
      ),
  };
}

const SEMANTIC_MODEL = "cache-outage-semantic";
const EXACT_MODEL = "cache-outage-exact";
/// Served by a `backend: memory` policy — the other half of a mixed
/// deployment, which is the shape that can re-arm the degradation latch
/// on a backend that never fails.
const MEMORY_MODEL = "cache-outage-memory";
// Longer than the OLD 5s cool-off and shorter than the 30s one, so the
// window length alone decides whether the cache write pays a second
// budget. Non-streaming completions — the only responses this cache
// stores — routinely run this long.
const UPSTREAM_DELAY_MS = 7_000;

/** Two chat models, each with its own redis cache policy — one carrying a
 *  `semantic` block, one exact-only — plus the embedding model the
 *  semantic layer needs. The caller key is seeded LAST, per
 *  tests/e2e/AGENTS.md, so gating on it implies the whole set. */
async function seed(etcdRoot: string, embedBase: string, upstreamBase: string) {
  const seed = new SeedClient(new EtcdClient(), etcdRoot);
  const embedPk = await seed.createProviderKey({
    display_name: "cache-outage-embed-pk",
    secret: "sk-mock",
    api_base: `${embedBase}/v1`,
  });
  await seed.createModel({
    display_name: "cache-outage-embed",
    provider: "openai",
    model_name: "embed-mock",
    provider_key_id: embedPk.id,
