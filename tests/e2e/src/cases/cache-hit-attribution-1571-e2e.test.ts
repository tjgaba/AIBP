import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: what a response served from the cache is allowed to claim
// (AIBP-Cloud#1571).
//
// A cache hit contacts no upstream. Two things follow, and neither held
// before this suite existed.
//
// The line must SAY the cache served it. The access log carried no cache
// marker at all, so the only evidence of a hit was the absence of
// target-shaped fields — which is also what a request that failed before
// dispatch looks like. An operator reading by request id could not tell a
// Redis-served answer from one that never reached a provider.
//
// And it must not name a target it did not dispatch to. The pre-flight in
// `resolve_provider_key` runs for every entry that resolves to a single
// candidate, BEFORE the cache is consulted, so a direct model's hit line
// carried that model's mapping and a Model Group's did not — the reported
// asymmetry. The correction is not to fill the group in: which target
// produced the stored entry is recorded nowhere, and the candidate a
// request's strategy ranks first is not it. So the group reports no target,
// the ONE-target group (which does reach the pre-flight) reports none
// either, and the direct model keeps only what is a static property of its
// own row.
//
// Driven against the real binary because both halves are produced by
// different layers than the assertions read: the marker by the handler's
// own exit, the target fields by the request's attribution cell, and the
// usage-event attribution by a third path that reads neither.

const SLS_PROJECT = "aibp-e2e-chit";
const LOGSTORE = "chit-usage";
const CREDENTIAL_REF = "chitsls";

const CALLER_PLAINTEXT = "sk-cache-hit-attr-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** The harness's canned reply, with a caller-chosen `model` on it. */
function mockBody(model: string): unknown {
  return {
    id: `chatcmpl-${model}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content: "mock reply" },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
  };
}

/** Read one `name=value` field off a tracing text line, quoted or bare. */
function field(line: string, name: string): string | undefined {
  const m = line.match(new RegExp(`\\b${name}=(?:"([^"]*)"|([^\\s]+))`));
  if (!m) return undefined;
  return m[1] ?? m[2];
}

describe("cache-hit attribution e2e (AIBP-Cloud#1571)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let upstreamA: OpenAiUpstream | undefined;
  let upstreamB: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let soloPkId = "";
  let targetAPkId = "";
  let singleModelId = "";

  /**
   * This request's access-log line. The per-attempt `provider call
   * completed` line shares the request id, so the predicate pins the
   * access log's own message too.
   */
  const accessLine = (requestId: string): Promise<string> =>
    waitForLogLine(
      app!,
      (l) =>
        l.includes("proxy request completed") &&
        field(l, "request_id") === requestId,
      `the access-log line of ${requestId}`,
    );

  async function chat(
    model: string,
    content: string,
  ): Promise<{ status: number; requestId: string; cache: string }> {
    const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({ model, messages: [{ role: "user", content }] }),
    });
    const requestId = res.headers.get("x-aibp-request-id") ?? "";
    const cache = res.headers.get("x-aibp-cache") ?? "";
    await res.text();
    return { status: res.status, requestId, cache };
  }

  /** The exported usage row for one request id. */
  async function usageRow(requestId: string): Promise<Map<string, string>> {
    return waitForSlsLog(
      sls!,
      LOGSTORE,
      (l) => l.get("request_id") === requestId,
      `usage row for ${requestId}`,
    );
  }

  /** Sum `aibp_usage_events_emitted_total` over one `provider_key_id`. */
  async function usageEventsFor(providerKeyId: string): Promise<number> {
    const res = await fetch(`${app!.metricsUrl}/metrics`);
    const body = await res.text();
    let total = 0;
    for (const line of body.split("\n")) {
      if (!line.startsWith("aibp_usage_events_emitted_total{")) continue;
      if (!line.includes(`provider_key_id="${providerKeyId}"`)) continue;
      total += Number(line.slice(line.lastIndexOf(" ") + 1)) || 0;
    }
    return total;
