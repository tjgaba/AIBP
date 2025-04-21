import { createHash } from "node:crypto";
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

// E2E: /v1/responses end-to-end. The OpenAI Responses API
// (introduced 2024) is the recommended endpoint for new
// integrations and is rapidly displacing /v1/chat/completions in
// new code. Prior to this file, the gateway had **zero** e2e
// coverage on /v1/responses.
//
// Two user journeys pinned, both derived from the gateway's own
// published contract in `docs/api-proxy.md` §4.6:
//
//   1. Happy path (OpenAI) — POST /v1/responses with an OpenAI-provider
//      Model. Gateway dispatches to upstream's /v1/responses
//      (NOT /v1/chat/completions), caller receives the upstream's
//      Responses-shape body byte-for-byte, with the configured
//      Model's display name translated to upstream model_name.
//
//   2. Cross-provider (#825) — POST /v1/responses with a non-OpenAI
//      Model. The gateway no longer rejects with 400; it bridges the
//      Responses request through the canonical ChatFormat to the
//      provider's native endpoint and re-encodes the reply into the
//      Responses shape. (Anthropic streaming/tool coverage lives in
//      responses-cross-provider-e2e; here we pin the OpenAI-compatible
//      deepseek bridge as the representative non-OpenAI case.)
//
// References:
// - OpenAI Responses API spec
//   <https://platform.openai.com/docs/api-reference/responses>
// - Gateway's own /v1/responses contract: `docs/api-proxy.md` §4.6

const CALLER_PLAINTEXT = "sk-resp-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Distinctive content the upstream emits, so a regression that
// silently substituted a generic body would surface here.
const UPSTREAM_REPLY_TEXT = "Hello from /v1/responses!";

describe("responses endpoint e2e: /v1/responses dispatch + provider mismatch", () => {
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
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  test("OpenAI provider: caller receives upstream Responses body byte-for-byte", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    // Mock upstream returns an OpenAI Responses-shape body. Note
    // this is a different envelope from /v1/chat/completions:
    // top-level `output` array of content-block messages, not
    // `choices[].message`. Per OpenAI Responses API spec.
    const upstream = await startOpenAiUpstream({
