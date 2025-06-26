import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: what happens between SIGTERM and the process exiting.
//
// A load balancer learns that a replica is going away by polling its
// health check, so it keeps routing new connections for one check
// interval after `/readyz` starts answering 503. Closing the listener at
// signal time refuses every connection routed inside that window — which
// is how a rolling update surfaces at the caller as 502/503 even though
// nothing is actually broken.
//
// So the gateway keeps serving after the signal: `/readyz` flips
// immediately, new connections are still accepted for at least
// `shutdown.min_drain_secs`, and the listener only closes once nothing is
// left in flight. Responses carry `Connection: close` throughout, so a
// pooling client retires its connections as it uses them rather than
// holding idle ones open until the listener disappears.

const CALLER_PLAINTEXT = "sk-graceful-drain-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const DRAIN_WINDOW_SECS = 5;
/** Longer than the drain window, so it is still running when it elapses. */
const SLOW_UPSTREAM_MS = 9_000;

function chatBody(): string {
  return JSON.stringify({
    model: "graceful-drain",
    messages: [{ role: "user", content: "hi" }],
  });
}

async function chat(proxyUrl: string): Promise<Response> {
  return fetch(`${proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: chatBody(),
  });
}

async function readyzStatus(proxyUrl: string): Promise<number | "refused"> {
  try {
    const res = await fetch(`${proxyUrl}/readyz`);
    await res.text();
    return res.status;
  } catch {
    return "refused";
  }
}

/** Poll until `check` holds, or fail with `what`. */
async function waitUntil(
  check: () => boolean,
  what: string,
  timeoutMs = 10_000,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (check()) return;
    await new Promise((r) => setTimeout(r, 25));
  }
  throw new Error(`timed out waiting for ${what}`);
}

/** Poll until `/readyz` reports the expected status, or time out. */
async function waitReadyz(
  proxyUrl: string,
  want: number | "refused",
