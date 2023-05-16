import { createHash, randomUUID } from "node:crypto";
import { afterAll, afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  etcdEndpoint,
  ProxyClient,
  SeedClient,
  spawnApp,
  startEtcdRelay,
  startOpenAiUpstream,
  type EtcdRelay,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// The two `etcd.*_timeout_ms` keys. Until they were wired, both were
// accepted by the config parser and read by nothing: a configuration
// range read that never answered stayed in flight forever, and the
// instance served nothing while producing no error that explained why.
//
// These specs pin the contract an operator sees — the bound aborts such
// a read and hands the supervisor a retryable failure; unset AND `0`
// both leave the read unbounded, with no implicit default, which is what
// keeps a large configuration set bootable; the watch stream is exempt,
// so a set bound does not tear down a quiet watch.
//
// Most of them drive the gateway through a TCP relay standing in for
// etcd, which is what makes a call that never completes reproducible:
// `hold()` accepts the connection and forwards nothing.

const MODEL = "etcd-timeout-model";
const SECOND_MODEL = "etcd-timeout-model-after-idle";
const CALLER_PLAINTEXT = "sk-etcd-timeout-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

/** The supervisor's retry log line, emitted at WARN on every failed cycle. */
const BACKOFF_LINE = "etcd watch failed; backing off before reconnect";
/** The abort's own wording, so a failure of a different kind can't pass. */
const TIMEOUT_LINE = "exceeded etcd.request_timeout_ms";

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

/** Poll the captured output until `needle` appears at least `count` times. */
async function waitForOutput(
  app: SpawnedApp,
  needle: string,
  timeoutMs: number,
  count = 1,
): Promise<number> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const seen = app.output().split(needle).length - 1;
    if (seen >= count || Date.now() >= deadline) return seen;
    await sleep(100);
  }
}

/**
 * Poll `model` until the gateway answers 200 for it, or the budget runs
 * out. A refused connection counts as "not yet": the proxy listener binds
 * only once a configuration has been applied, which in these specs is
 * after the read the relay was holding finally lands.
 *
 * Two ways to run out of budget, and they need different reports. If the
 * gateway answered at all, the last status is returned and the caller's
 * `toBe(200)` names it. If every attempt was refused, there is no status
 * to report — returning `0` would fail as "expected 0 to be 200" and lose
 * the transport cause — so the last error is raised instead.
 */
async function waitForChat(app: SpawnedApp, model: string, timeoutMs: number): Promise<number> {
  const proxy = new ProxyClient(app.proxyUrl, CALLER_PLAINTEXT);
  const deadline = Date.now() + timeoutMs;
  let status = 0;
  let lastError: unknown;
  for (;;) {
    try {
      status = (await proxy.chat({ model, messages: [{ role: "user", content: "hi" }] })).status;
      lastError = undefined;
    } catch (err) {
      status = 0;
      lastError = err;
    }
    if (status === 200) return status;
    if (Date.now() >= deadline) {
      if (lastError !== undefined) {
        throw new Error(
          `no response for model ${model} within ${timeoutMs} ms — the proxy listener never bound`,
          { cause: lastError },
        );
      }
      return status;
    }
    await sleep(500);
  }
}

describe("etcd.dial_timeout_ms & etcd.request_timeout_ms", () => {
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;
  let upstream: OpenAiUpstream | undefined;
  const apps: SpawnedApp[] = [];
  const relays: EtcdRelay[] = [];

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
  });

  afterEach(async () => {
    await Promise.all(apps.splice(0).map((a) => a.exit()));
    await Promise.all(relays.splice(0).map((r) => r.stop()));
  });

  afterAll(async () => {
    await upstream?.close();
  });

  /** A model reachable through a mock upstream, written to the real etcd. */
