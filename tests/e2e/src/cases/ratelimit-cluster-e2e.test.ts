import { createHash, randomUUID } from "node:crypto";
import { request, type IncomingMessage } from "node:http";
import { connect, createServer, type Server, type Socket } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  etcdEndpoint,
  SeedClient,
  ProxyClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { metricDelta, scrapeMetrics } from "../harness/metrics.js";

// E2E: cluster-level rate limiting (api7/AIBP-Cloud#798).
//
// Two DP replicas behind one shared etcd (same config → same ApiKey
// entry id → same rate-limit bucket) and one shared Redis. With an
// ApiKey capped at RPM=1, the first request to replica A succeeds and a
// second request to replica B — a DIFFERENT process — is already
// rate-limited (429 + Retry-After). This is the exact repro from the
// issue (curl :3000 then :3001).
//
// The contrast suite below runs the same shape with the default
// `memory` backend and shows BOTH replicas serve the request: per-
// process counters multiply the limit by the replica count, which is
// the bug #798 fixes.

const CALLER_PLAINTEXT = "sk-rl-cluster-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const PASSTHROUGH_CALLER_PLAINTEXT = "sk-rl-cluster-passthrough-caller";
const PASSTHROUGH_CALLER_KEY_HASH = createHash("sha256")
  .update(PASSTHROUGH_CALLER_PLAINTEXT)
  .digest("hex");
const PASSTHROUGH_ROUTE = "rl-cluster-passthrough";
const PASSTHROUGH_PREFIX = "/rl-cluster-passthrough";
// Short enough to prove a live stream renews its lease, while leaving a
// generous interval for CI scheduling around the three-second assertion.
const PASSTHROUGH_CONCURRENCY_TTL_SECS = 1;
const PASSTHROUGH_WAIT_BEYOND_TTL_MS = 3_000;
const PASSTHROUGH_502_SSE = 'event: upstream_error\ndata: {"message":"still-live"}\n\n';
// Keep a full CI-scheduling cushion after the cross-TTL probe, then wait for
// this explicit EOF before asserting that the shared slot is released.
const PASSTHROUGH_502_EOF_DELAY_MS = PASSTHROUGH_WAIT_BEYOND_TTL_MS + 3_000;
const LEASE_LOSS_SLS_CREDENTIAL_REF = "rate_limit_lease_loss";
const LEASE_LOSS_SLS_PROJECT = "aibp-e2e-obs";
const LEASE_LOSS_SLS_LOGSTORE = "rate-limit-lease-loss";

const ETCD_ENDPOINT = etcdEndpoint();
const REDIS_URL = process.env.AIBP_E2E_REDIS ?? "redis://127.0.0.1:6379";

/** RESP-level PING so the suite skips honestly when no redis is reachable
 *  (CI provisions redis:7-alpine on :6379). */
async function redisPing(url: string): Promise<boolean> {
  const m = /^redis:\/\/(?:[^@/]*@)?([^:/]+)(?::(\d+))?/.exec(url);
  if (!m) return false;
  const host = m[1];
  const port = m[2] ? Number(m[2]) : 6379;
  return new Promise((resolve) => {
    const sock = connect({ host, port }, () => sock.write("PING\r\n"));
    const done = (ok: boolean) => {
      sock.destroy();
      resolve(ok);
    };
    sock.once("data", (buf) => done(buf.toString().startsWith("+PONG")));
    sock.once("error", () => done(false));
    sock.setTimeout(1000, () => done(false));
  });
}

/**
 * One command over a fresh RESP connection, as an array of bulk strings.
 *
 * Used only for isolated Redis state in this suite. The ACL case needs a
 * credential the server rejects and then accepts, and the lease-loss cases
 * remove a member from their unique per-run concurrency bucket.
 */
async function redisCommand(url: string, args: string[]): Promise<string> {
  const m = /^redis:\/\/(?:[^@/]*@)?([^:/]+)(?::(\d+))?/.exec(url);
  if (!m) throw new Error(`not a redis url: ${url}`);
  const host = m[1];
  const port = m[2] ? Number(m[2]) : 6379;
  const payload =
    `*${args.length}\r\n` + args.map((a) => `$${Buffer.byteLength(a)}\r\n${a}\r\n`).join("");
  return new Promise((resolve, reject) => {
    const sock = connect({ host, port }, () => sock.write(payload));
    sock.once("data", (buf) => {
      sock.destroy();
      const text = buf.toString();
      if (text.startsWith("-")) reject(new Error(text.trim()));
      else resolve(text);
    });
    sock.once("error", (e) => {
      sock.destroy();
      reject(e);
    });
    sock.setTimeout(2000, () => {
      sock.destroy();
      reject(new Error("redis command timed out"));
    });
  });
}

/** A shared etcd block so two replicas read ONE config namespace — the
 *  ApiKey then has a single entry id across both, which is the rate-limit
 *  bucket key. (`spawnApp` otherwise gives each app a unique prefix.) */
function sharedEtcd(prefix: string) {
  return {
    endpoints: [ETCD_ENDPOINT],
    prefix,
  };
}

function chatRequest(proxyUrl: string, model: string): Promise<Response> {
  return fetch(`${proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: "hello" }],
    }),
  });
}

function rawPost(
  url: string,
  headers: Record<string, string>,
  body: string,
): Promise<IncomingMessage> {
  return new Promise((resolve, reject) => {
    const req = request(url, { method: "POST", headers }, resolve);
    req.once("error", reject);
    req.end(body);
  });
}

function readRawBody(response: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    response.on("data", (chunk: Buffer) => chunks.push(chunk));
    response.once("error", reject);
    response.once("end", () => resolve(Buffer.concat(chunks)));
  });
}

function beforeTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error(`stream did not terminate within ${timeoutMs}ms`)),
      timeoutMs,
    );
    void promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (error: unknown) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}

/** Seed one model + an RPM=1 ApiKey into the SHARED config namespace —
 *  both replicas pick it up over the same etcd watch. */
async function seed(etcdRoot: string, upstreamBase: string, model: string) {
  const seed = new SeedClient(new EtcdClient(), etcdRoot);
  const pk = await seed.createProviderKey({
    display_name: `${model}-pk`,
    secret: "sk-mock",
    api_base: `${upstreamBase}/v1`,
  });
  await seed.createModel({
    display_name: model,
    provider: "openai",
    model_name: "gpt-4o-mini",
    provider_key_id: pk.id,
  });
  await seed.createApiKey({
    key_hash: CALLER_KEY_HASH,
    allowed_models: [model],
    rate_limit: { rpm: 1 },
  });
}

/** Wait until `model` is visible on `proxyUrl` without spending the RPM=1
 *  budget (listModels does not consume a request slot). */
async function waitModelLive(proxyUrl: string, model: string) {
  const probe = new ProxyClient(proxyUrl, CALLER_PLAINTEXT);
  await waitConfigPropagation(async () => {
    const res = await probe.listModels();
    if (res.status !== 200) return false;
    const data = (res.body as { data?: Array<{ id?: string }> }).data ?? [];
    return data.some((m) => m.id === model);
  });
}

describe("rate limit is shared across replicas with backend=redis (#798)", () => {
  let appA: SpawnedApp | undefined;
  let appB: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let infraReady = false;
  const prefix = `/aibp-e2e-rl-${randomUUID()}`;
  const model = "rl-cluster";

  beforeAll(async () => {
    infraReady = (await new EtcdClient().ping()) && (await redisPing(REDIS_URL));
    if (!infraReady) return;

    upstream = await startOpenAiUpstream();
    const extra = {
      etcd: sharedEtcd(prefix),
      ratelimit: { backend: "redis", redis: { url: REDIS_URL } },
    };
    appA = await spawnApp({ extra });
    appB = await spawnApp({ extra });
    await seed(prefix, upstream.baseUrl, model);
    await waitModelLive(appA.proxyUrl, model);
    await waitModelLive(appB.proxyUrl, model);
  });

  afterAll(async () => {
    await appA?.exit();
    await appB?.exit();
    await upstream?.close();
    // The harness cleans the unique prefixes it generated, not our shared
    // override — drop it ourselves. Skip when infra was unavailable (the
    // suite skipped) so teardown doesn't fail on an unreachable etcd.
    if (infraReady) await new EtcdClient().deletePrefix(prefix);
  });

  test("first call on A succeeds, second call on B is 429", async (ctx) => {
    if (!infraReady || !appA || !appB) {
      ctx.skip();
      return;
    }

    // The limiter buckets on fixed wall-clock minutes, so a burst that
    // straddles a boundary gets a fresh allowance and the 429 assertion
    // below flaps. Keep the whole burst inside one window.
    await awaitWindowHeadroom();
    const first = await chatRequest(appA.proxyUrl, model);
    expect(first.status).toBe(200);
    await first.body?.cancel();

    // Different process, shared Redis counter → already over the cap.
    const second = await chatRequest(appB.proxyUrl, model);
    expect(second.status).toBe(429);
