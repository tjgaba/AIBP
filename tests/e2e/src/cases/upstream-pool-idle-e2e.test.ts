import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for `upstream.pool_idle_timeout_secs` (AIBP-Cloud#1122, #1126).
//
// The setting exists because a hop between the gateway and the provider
// (load balancer, NAT gateway, service mesh) closes idle connections on
// its own schedule. If the gateway's pool outlives that schedule, it
// eventually hands out a connection the far end has already dropped and
// the request fails with an opaque transport error.
//
// The failure itself only reproduces deterministically when the far end
// disappears *silently* (a dropped NAT mapping, no FIN) — hyper detects a
// clean FIN and discards the connection before reusing it. What is
// testable, and what the fix actually turns on, is whether the pool
// expires a connection at the configured deadline at all: with the knob
// set, a request after the deadline must open a new connection; without
// it, reqwest's own 90s default keeps the old one. An upstream that never
// closes first isolates the gateway's behaviour from the peer's.

const CALLER_PLAINTEXT = "sk-pool-idle-1126";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const POOL_IDLE_S = 1;
const IDLE_GAP_MS = POOL_IDLE_S * 1000 + 1500;

interface CountingUpstream {
  baseUrl: string;
  /** TCP connections accepted so far. */
  connections(): number;
  close(): Promise<void>;
}

/** An OpenAI-shaped upstream that counts accepted TCP connections and
 *  never closes an idle one first. */
async function startCountingUpstream(): Promise<CountingUpstream> {
  let connections = 0;
  const server: Server = createServer((_req, res) => {
    res.statusCode = 200;
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        id: "cmpl-pool",
        object: "chat.completion",
        created: 0,
        model: "gpt-4o-mini",
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );
  });
  // Well above the idle gap: whichever side closes, it is not this one.
  server.keepAliveTimeout = 120_000;
  server.headersTimeout = 125_000;
  server.on("connection", () => {
    connections += 1;
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    connections: () => connections,
    close: () =>
      new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
