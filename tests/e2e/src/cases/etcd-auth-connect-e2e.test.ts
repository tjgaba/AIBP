import { randomUUID } from "node:crypto";
import { connect } from "node:net";
import { afterEach, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  etcdEndpoint,
  spawnApp,
  startEtcdRelay,
  type EtcdRelay,
  type SpawnedApp,
} from "../harness/index.js";

// `Client::connect` performs I/O only when etcd credentials are
// configured — it issues the `Authenticate` RPC — so the same gateway
// used to start in two opposite ways depending on a key that has nothing
// to do with reachability. Without credentials it started, held the proxy
// listener closed and waited for etcd however long that took; with them,
// an etcd that was down failed the connect and the process exited.
//
// These specs pin the split that replaced it. An etcd that never
// answered is waited out on the supervisor's retry loop, exactly as the
// unauthenticated deployment is. Credentials etcd answered and refused
// still end the boot, because no amount of waiting fixes them.
//
// The password is real config here: the gateway reads it from the env
// var `etcd.password_env` names.
const ETCD_USER = "e2e-auth-probe";
const PASSWORD_ENV = "ETCD_E2E_PASSWORD";

/** The supervisor's retry log line, emitted at WARN on every failed cycle. */
const BACKOFF_LINE = "etcd watch failed; backing off before reconnect";
/** The boot's own wording for "not reachable, carrying on anyway". */
const DEFERRED_LINE = "etcd is not reachable yet";
/** What a refusal has to be reported as, whatever etcd's own message says. */
const REFUSED_LINE = "etcd rejected the connection";
/** The supervisor's line for a refusal it meets after the boot is past. */
const REFUSED_AFTER_BOOT_LINE = "etcd refused this gateway's credentials";
/** What an outstanding dial repeats while it is still outstanding. */
const STILL_DIALLING_LINE = "still connecting to etcd";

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

describe("etcd credentials: unreachable is waited out, refused is not", () => {
  let etcdReachable = false;
  const apps: SpawnedApp[] = [];
  const relays: EtcdRelay[] = [];

  beforeAll(async () => {
