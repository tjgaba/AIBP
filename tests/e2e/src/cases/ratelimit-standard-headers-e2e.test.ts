import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  awaitWindowHeadroom,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { harnessRequest } from "../harness/http.js";

// E2E: the standard rate-limit headers on a gateway-produced 429.
//
// A caller that hits a limit needs to learn, from the response alone,
// what the cap was, that it has nothing left, and when to come back.
// This spec reads the RAW response rather than going through an SDK:
// an SDK normalises header access and silently retries, so an
// SDK-level assertion cannot show what is actually on the wire — which
// is the artifact being pinned here.
//
// Contract, per dimension that refused:
//   x-ratelimit-limit      the cap of the dimension that refused
//   x-ratelimit-remaining  headroom left under it (0 on a refusal)
//   x-ratelimit-reset      delta-seconds until it lets the caller back
//   retry-after            same wait, so either header can drive back-off
//   x-ratelimit-scope      AIBP extension: WHICH dimension refused —
//                          `x-ratelimit-limit: 1` is otherwise
//                          indistinguishable between a request cap, a
//                          token cap and a concurrency cap, whose units
//                          all differ
//
// The trio is emitted ONLY when the gateway's own limiter refused. A
// 200, an upstream 429 and a budget rejection all leave it absent, so
// its presence is what tells a caller whose limit it hit. The 200 half
// of that is asserted here; the other two are pinned on the renderer
// (`crates/aibp-proxy/src/error.rs`), which is where the decision
// lives.

const RPM_PLAINTEXT = "sk-rlh-rpm";
const TPM_PLAINTEXT = "sk-rlh-tpm";
const CONC_PLAINTEXT = "sk-rlh-conc";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const FAST_MODEL = "rlh-fast";
const SLOW_MODEL = "rlh-slow";

/** Upstream stall for the concurrency case, in ms. */
const SLOW_UPSTREAM_MS = 2_000;

interface RawResponse {
  status: number;
  headers: Record<string, string>;
}

async function rawChat(
  proxyUrl: string,
  apiKey: string,
  model: string,
): Promise<RawResponse> {
  const res = await harnessRequest(`${proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${apiKey}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: "hi" }],
    }),
  });
  // Drain so the connection is not left half-read between calls.
  await res.body.text();
  const headers: Record<string, string> = {};
  for (const [k, v] of Object.entries(res.headers)) {
    headers[k.toLowerCase()] = Array.isArray(v) ? v.join(", ") : String(v ?? "");
  }
  return { status: res.statusCode, headers };
}

/**
 * Assert the four contracted headers plus the scope extension, and
 * return the parsed reset so a caller can bound it against the window
 * the refusing dimension actually has.
 */
function expectStandardHeaders(
  res: RawResponse,
  expected: { limit: number; scope: string },
): number {
  expect(res.status).toBe(429);
