import { createHash } from "node:crypto";
import { beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: UsageEvent emission on /v1/images/generations (#407) and
// /v1/audio/transcriptions (#406) — completes the #226 non-chat
// UsageEvent tracker (6/6 endpoints).
//
// Pre-fix both handlers emitted only an AccessLog + metrics; no
// UsageEvent → the requests were invisible to cp-api's budget ledger
// and /logs analytics. This drives real requests through the DP binary
// and asserts the DP's own `aibp_usage_events_emitted_total` counter
// (added in #408) increments for handler="images" / handler="audio".
//
// Token-based cost (gpt-image-1 / gpt-4o-transcribe usage blocks) is
// covered by the Rust unit tests; legacy duration/per-image cost
// (whisper-1 / dall-e-3) is a documented cross-repo follow-up.
//
// References:
// - OpenAI images object (usage): https://platform.openai.com/docs/api-reference/images/object
// - OpenAI audio (usage): https://platform.openai.com/docs/api-reference/audio
// - Issues: api7/AIBP-Cloud#406, #407

const CALLER_PLAINTEXT = "sk-audio-images-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("audio + images UsageEvent emission (#406/#407)", () => {
  let etcdReachable = false;

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
  });

  test("image generation emits a usage event (handler=images, #407)", async (ctx) => {
    if (!etcdReachable) {
      ctx.skip();
      return;
    }
    const upstream: OpenAiUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        created: 1_700_000_000,
        data: [{ b64_json: "aGVsbG8=" }],
