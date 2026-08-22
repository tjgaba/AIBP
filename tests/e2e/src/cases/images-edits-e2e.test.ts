import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: /v1/images/edits end-to-end (AIBP-Cloud#1360).
//
// The image-editing models take the source image(s), optional mask,
// prompt, and every tuning parameter in one multipart/form-data body.
// The gateway drains the form, rewrites the `model` field to the
// upstream model id, rebuilds the form, and forwards it — every other
// field (file bytes included) must arrive at the upstream intact.
//
// User journeys pinned:
//
//   1. Caller POSTs an OpenAI-shape multipart edit request. Gateway
//      forwards to the upstream's /v1/images/edits as multipart with
//      only `model` rewritten; the upstream JSON (b64_json + usage)
//      returns to the caller intact, and a UsageEvent is emitted with
//      the upstream's token block.
//   2. A model on a non-OpenAI provider is rejected 400 at the gateway
//      boundary; the upstream is never contacted.
//
// References:
// - OpenAI Images edit API:
//   <https://platform.openai.com/docs/api-reference/images/createEdit>

const CALLER_PLAINTEXT = "sk-img-edits-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// ASCII markers standing in for PNG bytes — the mock upstream captures
// bodies as utf8 strings, so ASCII markers survive capture while still
// traveling through the gateway as opaque file parts.
const FAKE_IMAGE_BYTES = "PNG-FAKE-IMAGE-BYTES-e2e";
const FAKE_IMAGE_BYTES_2 = "PNG-FAKE-SECOND-IMAGE-e2e";
const FAKE_MASK_BYTES = "PNG-FAKE-MASK-BYTES-e2e";

describe("images edits e2e: /v1/images/edits multipart forward + model translation", () => {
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
        // OpenAI Images edit response shape per
        // <https://platform.openai.com/docs/api-reference/images/object>:
        // gpt-image models return b64_json plus a usage token block.
        created: 1_700_000_000,
        data: [{ b64_json: "aGVsbG8=" }],
        usage: { input_tokens: 50, output_tokens: 1056, total_tokens: 1106 },
      },
    });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "img-edits-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "img-edits-e2e",
      provider: "openai",
      model_name: "gpt-image-2",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["img-edits-e2e"],
