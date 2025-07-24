import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: concurrency / inter-caller isolation. Per docs
// `docs/api-proxy.md` §2 status→error.type table:
//
//   | 429 | rate_limit_exceeded / budget_exceeded |
//   |     | RPM/TPM/concurrency/budget cap |
//
// One contract pinned here:
//
//   - Per-caller rate-limit isolation — when caller A is rate-
//     limited, caller B's quota is unaffected. Rate limits are
//     per-ApiKey, not global. Without this contract, a single
//     noisy customer could exhaust the gateway's quota for
//     everyone else.
//
// (Concurrency-cap rejections deliberately surface as the same
// `429 rate_limit_exceeded` as RPM/TPM caps — the gateway does
// not distinguish concurrency from request rate at the wire-error
// level. See PR #178 / issue #173.)
//
// Prior to this file, the gateway had **zero** e2e coverage on
// inter-caller isolation — the existing `ratelimit-e2e.test.ts`
// covers per-RPM-rejection for a single caller but not isolation
// across callers.
//
// References:
// - Gateway's own §2 status→type table:
//   `docs/api-proxy.md` §2 (line ~52)
// - Gateway's `rate_limit.concurrency` schema:
//   `docs/api-admin.md` §4.2 example
//   (`"rate_limit": {"rpm": 60, "concurrency": 10}`)
// - OpenAI error envelope:
//   <https://platform.openai.com/docs/guides/error-codes/api-errors>

const CALLER_A_PLAINTEXT = "sk-conc-caller-a";
const CALLER_A_KEY_HASH = createHash("sha256")
  .update(CALLER_A_PLAINTEXT)
  .digest("hex");
const CALLER_B_PLAINTEXT = "sk-conc-caller-b";
const CALLER_B_KEY_HASH = createHash("sha256")
  .update(CALLER_B_PLAINTEXT)
  .digest("hex");
const CALLER_C_PLAINTEXT = "sk-conc-caller-c";
const CALLER_C_KEY_HASH = createHash("sha256")
  .update(CALLER_C_PLAINTEXT)
  .digest("hex");

describe("concurrency e2e: rate-limit isolation across callers", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
  });

  afterAll(async () => {
