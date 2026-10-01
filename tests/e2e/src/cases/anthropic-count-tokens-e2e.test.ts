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

// E2E: Anthropic `/v1/messages/count_tokens` through the DP (#418).
//
// The Anthropic SDK exposes this as `anthropic.messages.countTokens(...)`
// — the documented, billing-relevant endpoint callers use to size a
// prompt before a paid `/v1/messages` call. Before #418 the route was
// unregistered and the DP returned a bare 404. This test drives the
// endpoint the way a real Anthropic-SDK / Claude-Code caller does (raw
// HTTP with the `x-api-key` + `anthropic-version` auth shape, since there
// is no Anthropic SDK in this harness) and asserts the externally
// observable contract:
//
//   - the caller gets 200 with `{"input_tokens": <number>}`;
//   - the gateway forwarded to the Anthropic upstream's
//     `/v1/messages/count_tokens` sub-route (NOT `/v1/messages`);
//   - it rewrote the `model` alias to the upstream id;
//   - it spoke the Anthropic auth shape (`x-api-key` +
//     `anthropic-version`), not `Authorization: Bearer`.
//
// The mock-upstream harness is path-agnostic, so feeding it the
// count_tokens response body lets it stand in for Anthropic's
// `/v1/messages/count_tokens`. `receivedRequests` confirms the path and
// request shape the gateway actually sent.
//
// Reference:
// - Anthropic Count Message Tokens API:
//   <https://platform.claude.com/docs/en/api/messages-count-tokens>
//   (`POST /v1/messages/count_tokens` → `{"input_tokens": <int>}`).

const CALLER_PLAINTEXT = "sk-ct-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const UPSTREAM_MODEL_ID = "claude-haiku-4-5-20251001";
const MODEL_ALIAS = "ct-e2e";

describe("anthropic count_tokens e2e: /v1/messages/count_tokens through the DP (#418)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      // Anthropic's documented count_tokens response shape.
      nonStreamBody: { input_tokens: 42 },
    });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Anthropic bridge appends the path to the bare host (no `/v1`).
    const pk = await seed.createProviderKey({
      display_name: "ct-e2e-pk",
      secret: "sk-ant-mock",
