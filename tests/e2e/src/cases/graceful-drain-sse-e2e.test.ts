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

// E2E: a streaming response counts as in-flight for the whole time bytes
// may still flow, not just until the handler hands the response back.
//
// Axum polls a response body AFTER the middleware that produced it has
// returned, so a drain gate released at that point reads zero while an SSE
// stream is still running. The listener would then close as soon as the
// minimum window elapsed — under exactly the traffic shape an AI gateway
// carries most of, and for exactly the load balancer the window exists to
// outlast: one slower to withdraw the instance than the window is long.

const CALLER_PLAINTEXT = "sk-graceful-drain-sse-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const DRAIN_WINDOW_SECS = 3;
/** 10 events, one per second: the stream outlives the window several times over. */
const SSE_EVENT_COUNT = 10;
const SSE_EVENT_DELAY_MS = 1_000;

async function tcpAccepts(proxyUrl: string): Promise<boolean> {
  try {
    const res = await fetch(`${proxyUrl}/readyz`);
    await res.text();
    return true;
  } catch {
    return false;
  }
}

describe("graceful drain e2e: a live SSE stream holds the listener open", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

