import { createHash, randomUUID } from "node:crypto";
import { connect } from "node:net";
import { afterAll, afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startEtcdRelay,
  startOpenAiUpstream,
  type AppOverrides,
  type EtcdRelay,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// The proxy listener binds only after the gateway has applied a
// configuration. Before, it bound while the first configuration read was
// still in flight, so a platform that reads "the TCP port accepts" as
// "this instance is ready" routed client traffic to a gateway that knew
// no API keys and answered every request 401 invalid_api_key.
//
// These specs drive the gateway through a TCP relay standing in for etcd,
// which is what makes the first read's timing controllable: held (the
// read never completes), refused (the read fails and the supervisor
// retries), or forwarding.

const MODEL = "startup-gate-model";
const CALLER_PLAINTEXT = "sk-startup-gate-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

function proxyPort(app: SpawnedApp): number {
  return Number(new URL(app.proxyUrl).port);
}

/** True when a TCP connection to `port` on loopback is accepted. */
function tcpAccepts(port: number, timeoutMs = 1_000): Promise<boolean> {
  return new Promise((resolve) => {
    const sock = connect(port, "127.0.0.1");
    const settle = (accepted: boolean) => {
      sock.destroy();
      resolve(accepted);
    };
    sock.once("connect", () => settle(true));
    sock.once("error", () => settle(false));
    sock.setTimeout(timeoutMs, () => settle(false));
  });
}

/** Poll until the port accepts, or the budget runs out. */
async function waitForTcp(port: number, timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await tcpAccepts(port)) return true;
    await sleep(100);
  }
  return false;
}

/** The port must stay closed for the whole window, not merely at one instant. */
async function staysClosed(port: number, windowMs: number): Promise<void> {
  const deadline = Date.now() + windowMs;
  while (Date.now() < deadline) {
    expect(await tcpAccepts(port)).toBe(false);
    await sleep(100);
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

describe("the proxy listener waits for the first configuration", () => {
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;
  let upstream: OpenAiUpstream | undefined;
  const apps: SpawnedApp[] = [];
  const relays: EtcdRelay[] = [];

