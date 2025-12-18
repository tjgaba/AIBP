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

// E2E: a `team_member` rate-limit policy is a per-member DEFAULT for a
// team — it matches every key whose `team_id` equals the policy's
// `scope_ref`, but each member counts against an INDEPENDENT bucket
// keyed by the API key's `user_id`. Contrast with `team` scope, which
// pools one bucket across the whole team.
//
// With rpm=1 we assert three things:
//   1. member A's 2nd call → 429 (their own bucket is exhausted)
//   2. member B's 1st call → 200 (independent bucket; A doesn't throttle B)
//   3. a SECOND key owned by member A → 429 (the bucket is per user_id,
//      not per API key, so A can't dodge the cap by minting more keys)

const TEAM_ID = "team-tm-e2e";
const POLICY_ID = "11111111-1111-1111-1111-111111111111";

const KEY_A1 = "sk-tm-a1";
const KEY_A2 = "sk-tm-a2";
const KEY_B = "sk-tm-b";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

describe("rate limit e2e: team_member per-member default buckets", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    // Seed the policy FIRST (lower etcd revision) so that once the
    // probe sees the model (created below, higher revision) the policy
    // is guaranteed already applied — events arrive in revision order.
    await etcd.put(
      `${app.etcdPrefix}/rate_limit_policies/${POLICY_ID}`,
      JSON.stringify({
