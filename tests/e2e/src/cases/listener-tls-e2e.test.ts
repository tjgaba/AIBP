import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { mkdtemp, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { stringify as yamlStringify } from "yaml";
import { Agent, request } from "undici";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, etcdEndpoint, pickFreePorts, suiteThreadPerCore } from "../harness/index.js";

// E2E: `proxy.tls` / `admin.tls` actually serve HTTPS.
//
// Pins issue #473: both TLS config blocks were parsed into the config
// structs but never wired into the Axum listeners, so the ports kept
// serving plain HTTP while the docs claimed TLS. This spec configures a
// self-signed cert on both listeners and asserts:
//   1. HTTPS works on the proxy listener (`/livez`).
//   2. HTTPS works on the admin listener (`/livez`, unauthenticated).
//   3. A plain-HTTP request to the TLS proxy port does NOT succeed.

const BIN_PATH =
  process.env.AIBP_BIN ??
  join(process.cwd(), "..", "..", "target", "debug", "aibp");

const insecureAgent = new Agent({ connect: { rejectUnauthorized: false } });

async function waitForHttpsReady(url: string, timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  let lastErr: unknown;
  while (Date.now() < deadline) {
    try {
      const res = await request(url, { dispatcher: insecureAgent });
      res.body.dump();
      if (res.statusCode === 200) return;
    } catch (err) {
      lastErr = err;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`timed out waiting for ${url}: ${String(lastErr)}`);
}

describe("listener TLS (#473)", () => {
  let child: ChildProcess | undefined;
  let dir: string | undefined;
  let proxyPort = 0;
  let adminPort = 0;
