import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for #771: `window: "day"` on a RateLimitPolicy. Day was the one
// window whose token counter (`tpd`) is native end to end but that
// `PolicyWindow` did not offer — so a per-day token quota on a TEAM
// (the only scope kind policies can target and keys cannot) was
// inexpressible. Pre-#771 a policy row with `window: "day"` failed enum
// deserialization and the whole row was dropped, so both cases below
// answered 200 on every call.
//
//   1. team scope × day window × max_tokens: two keys on one team share
//      the day bucket — the first call commits its usage, the second
//      key's call is rejected once the pool is exhausted.
//   2. day window × max_requests maps to the native rpd counter (no
//      upscaling): the second request inside the same day is 429.

const KEY_A_PLAINTEXT = "sk-day-window-a";
const KEY_B_PLAINTEXT = "sk-day-window-b";
const KEY_C_PLAINTEXT = "sk-day-window-c";
const SENTINEL_PLAINTEXT = "sk-day-window-sentinel";
const TEAM_ID = "team-day-e2e";

// Upstream-reported usage per call: 16 tokens > the 10-token day pool,
// so ONE call exhausts it for the whole team.
const CHAT_BODY = {
  id: "chatcmpl-mock",
  object: "chat.completion",
  created: 0,
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "hi" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 8, completion_tokens: 8, total_tokens: 16 },
};

describe("rate limit e2e: day window (#771)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({ nonStreamBody: CHAT_BODY });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
