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

// E2E: a `provider: "byo"` model whose ProviderKey uses `adapter: anthropic`
// fronts a self-hosted / proxied Anthropic endpoint. Both Anthropic-native
// routes must treat it exactly like the catalog vendor:
//
//   - `/v1/messages` forwards the caller's body VERBATIM. The gateway used
//     to branch on the vendor id, so this model went through the
//     cross-provider bridge, which re-encodes the body from its normalized
//     form and drops caller-owned fields — `cache_control` among them,
//     which changes both prompt-cache behavior and what the upstream bills
//     (a 1h cache write is 2x the base input rate, 5m is 1.25x).
//   - `/v1/messages/count_tokens` serves it. The same vendor-id gate
//     rejected it outright with a 400, while its sibling `/v1/messages`
//     happily served the very same model.
//
// The converse also has to hold, and a first-party model on the same mock
// upstream is seeded here as its control: a request rewrite that exists
// because the upstream is NOT Anthropic must key on the vendor id and
// leave the catalog vendor alone. That is what the billing-attribution
// cases at the bottom of this file pin, in both directions.

const CALLER_PLAINTEXT = "sk-byo-anthropic-e2e";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const UPSTREAM_MODEL_ID = "claude-sonnet-4-5";
const MODEL_ALIAS = "byo-claude-e2e";
// A model on the SAME mock upstream reached through the `anthropic`
// catalog vendor, so the two differ in nothing but the vendor id.
const FIRST_PARTY_ALIAS = "first-party-claude-e2e";
const BILLING_LINE =
  "x-anthropic-billing-header: cc_version=2.1.0; cc_entrypoint=cli; cch=7f3a91;";

const anthropicHeaders = {
  "content-type": "application/json",
  "x-api-key": CALLER_PLAINTEXT,
  "anthropic-version": "2023-06-01",
};

describe("byo + anthropic adapter e2e: the Anthropic-native routes key on the adapter", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      // Serves both routes: the count_tokens body is what
      // `/v1/messages/count_tokens` returns; `/v1/messages` only needs a
      // 200 here since the assertions are on the REQUEST the DP sent.
      nonStreamBody: { input_tokens: 42 },
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "byo-anthropic-pk",
      secret: "sk-byo-upstream",
      api_base: upstream.baseUrl,
      // The combination under test: a vendor id that is NOT "anthropic",
      // with the Anthropic protocol declared on the adapter.
      provider: "byo",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: MODEL_ALIAS,
      provider: "byo",
      model_name: UPSTREAM_MODEL_ID,
      provider_key_id: pk.id,
    });
    const firstPartyPk = await seed.createProviderKey({
      display_name: "first-party-anthropic-pk",
      secret: "sk-first-party-upstream",
      api_base: upstream.baseUrl,
      provider: "anthropic",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: FIRST_PARTY_ALIAS,
      provider: "anthropic",
      model_name: UPSTREAM_MODEL_ID,
      provider_key_id: firstPartyPk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [MODEL_ALIAS, FIRST_PARTY_ALIAS],
    });
  });
