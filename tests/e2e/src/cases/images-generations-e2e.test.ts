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

// E2E: /v1/images/generations end-to-end. Per gateway docs
// `docs/api-proxy.md` §4.9:
//
//   > OpenAI Images API. Forwarded with the `model` field rewritten.
//
// Prior to this file, the gateway had **zero** e2e coverage on
// /v1/images/generations.
//
// One user journey pinned:
//
//   - Caller POSTs OpenAI-shape image-generation request to
//     /v1/images/generations. Gateway forwards to upstream's
//     /v1/images/generations with only the `model` field rewritten.
//     Caller receives upstream's response back unchanged.
//
// References:
// - Gateway's own /v1/images/generations contract:
//   `docs/api-proxy.md` §4.9
// - OpenAI Images API spec:
//   <https://platform.openai.com/docs/api-reference/images/create>

const CALLER_PLAINTEXT = "sk-img-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("images generations e2e: /v1/images/generations verbatim forward + model translation", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        // OpenAI Images API response shape per
        // <https://platform.openai.com/docs/api-reference/images/object>.
        created: Math.floor(Date.now() / 1000),
        data: [
          {
            url: "https://mock.example.com/img-1.png",
            revised_prompt: "A cat sitting in a sunbeam (refined).",
          },
        ],
      },
    });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "img-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "img-e2e",
      provider: "openai",
      model_name: "gpt-image-1",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["img-e2e"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("OpenAI-shape images.generations: caller body verbatim + model translated, response byte-for-byte", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    const headers = {
