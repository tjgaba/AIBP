import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the provider's own response id must be reachable from the plain
// application log, joined to the gateway request id the caller holds
// (AIBP-Cloud#1289).
//
// The contract is a triage journey, not a field: a caller reports a bad
// answer and quotes their `x-aibp-request-id`; the operator must be able to
// turn that into the id the provider's own console indexes by. That only
// works if ONE line carries both, so every assertion here is co-location on a
// single line rather than the mere presence of each id somewhere in the
// output.
//
// Kept as an E2E rather than a unit test because the two ids are produced in
// different places — the gateway id by the request-scoped tracing span in
// aibp-proxy, the provider id by the response/stream readers — and only a
// real binary serving a real request exercises the seam. The streamed case
// additionally covers the SSE generator, which hyper polls long after the
// access-log line for that request was already written: that is precisely the
// case the one-line-per-request access log structurally cannot carry, and the
// reason the per-attempt `provider call completed` line exists.

const CALLER_PLAINTEXT = "sk-provider-request-id-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Fixed per upstream, so a matching log line proves WHICH provider call it
// came from rather than merely that some id was printed.
const NONSTREAM_ID = "chatcmpl-e2e-nonstream-1289";
const STREAM_ID = "chatcmpl-e2e-stream-1289";
const RESPONSES_ID = "resp_e2e_1289";

async function call(
  app: SpawnedApp,
  path: string,
  body: unknown,
): Promise<{ status: number; requestId: string; text: string }> {
  const res = await fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
  const requestId = res.headers.get("x-aibp-request-id") ?? "";
  // Drain: a streamed body must run to completion before the end-of-stream
  // telemetry (and its log line) exists at all.
  const text = await res.text();
  return { status: res.status, requestId, text };
}

describe("provider_request_id reaches the access log and the plain log", () => {
  let app: SpawnedApp | undefined;
  let nonStreamUpstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let responsesUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
