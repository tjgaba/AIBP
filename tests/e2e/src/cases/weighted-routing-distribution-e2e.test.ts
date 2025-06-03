import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: weighted round-robin distribution. A virtual Model carries a
// Routing block with `strategy: "round_robin"` and two targets — `wr-a`
// (weight 70) and `wr-b` (weight 30). round_robin is smooth WEIGHTED
// round-robin (the nginx algorithm; AIBP-Cloud#1206 merged the former
// `weighted` strategy into it), so the gateway must dispatch traffic in
// an exact 70:30 ratio across the two targets.
//
// One contract pinned here:
//
//   - round_robin honours the integer `weight` field per target, and is
//     deterministic: smooth WRR is periodic with period = total weight
//     (100 here), and ANY window of one full period contains each
//     target exactly `weight` times — so 100 sequential requests land
//     at exactly 70/30 regardless of how many warm-up probes ran
//     before the counted batch.
//
// Reference: OpenAI Chat Completions API spec for the shape the
// caller sees (https://platform.openai.com/docs/api-reference/chat).

const CALLER_PLAINTEXT = "sk-wr-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const TOTAL_REQUESTS = 100;
const HEAVY_WEIGHT = 70;
const LIGHT_WEIGHT = 30;

describe("weighted round-robin distribution e2e: 70/30 split is exact over one WRR period", () => {
  let app: SpawnedApp | undefined;
  let upstreamA: OpenAiUpstream | undefined;
  let upstreamB: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstreamA = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-wr-a",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
