import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: same-target retries back off before re-hitting the upstream instead
// of hammering it immediately (issue 788 P2). A routing model with a single
// target and `retries: 2` against an always-503 upstream makes three
// attempts; the two inter-retry backoffs have a guaranteed exponential floor
// (250ms then 500ms — additive jitter only, never full-jitter-to-zero), so
// the whole request must take at least ~750ms. Without backoff the three
// attempts complete in single-digit milliseconds.
//
// The assertion is a LOWER bound on elapsed time, which the exponential
// floor makes non-flaky.
//
// The same router is exercised twice — non-streaming and `stream: true` —
// because the two dispatch loops are written separately in chat.rs and the
// streaming one used to ignore `retries` outright (AIBP-Cloud#1119).

const CALLER_PLAINTEXT = "sk-retry-backoff-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// 250ms (retry 1) + 500ms (retry 2) exponential floor, minus a safety margin
// so jitter/scheduling noise can't push a correct run under the threshold.
const MIN_EXPECTED_MS = 600;

describe("retry backoff e2e: same-target retries wait before re-hitting upstream", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

