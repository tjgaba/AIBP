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

// E2E: the two operator-facing outbound-header features on
// `ProviderKey.request`, exercised through a real gateway against a real
// upstream (AIBP-Cloud#1112 + #1167).
//
//   1. `default_headers` values carrying `${...}` request-context
//      variables — rendered per request, and DROPPED (not blanked) when a
//      variable has no value for that request.
//   2. `forward_client_headers` — the operator's allowlist of inbound
//      client headers to relay upstream, exact names and `x-*` globs.
//
// The security contracts are pinned alongside the happy paths, because
// they are the reason the default is "forward nothing": the caller's own
// `Authorization` / `x-api-key`, the gateway's `x-aibp-*` namespace, and
// the transport headers must never reach the provider — not even when the
// operator writes `"*"` in the allowlist. Precedence is asserted in the
// same direction the pipeline enforces it: gateway > operator > client.
//
// Coverage spans three dispatch families that build their upstream headers
// in different code: the OpenAI Bridge (`/v1/chat/completions`, streaming
// and not) and the Anthropic native passthrough (`/v1/messages`), which
// the issue calls out as the pair most likely to drift.
//
// Reference:
//   - LiteLLM's equivalent: `forward_client_headers_to_llm_api`
//     <https://docs.litellm.ai/docs/proxy/forward_client_headers>
//   - Anthropic beta headers (the canonical forwarding case)
//     <https://docs.anthropic.com/en/api/beta-headers>

const CALLER_PLAINTEXT = "sk-hdrctx-caller-PLAINTEXT-MARKER";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// A second caller on the same ProviderKey, with no team — proves an
// unresolvable `${request.api_key.team_id}` drops just that header.
const TEAMLESS_PLAINTEXT = "sk-hdrctx-teamless-PLAINTEXT-MARKER";
const TEAMLESS_KEY_HASH = createHash("sha256")
  .update(TEAMLESS_PLAINTEXT)
  .digest("hex");

const PROVIDER_SECRET = "sk-mock-provider-secret";
const TEAM_ID = "team-acme-42";
const USER_ID = "user-7";
const KEY_NAME = "acme-prod-key";

const ANTHROPIC_BODY = {
  id: "msg_01",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "hi" }],
  model: "claude-3-5-haiku-20241022",
  stop_reason: "end_turn",
  usage: { input_tokens: 5, output_tokens: 4 },
};

describe("upstream header context e2e: ${...} variables + client-header allowlist", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let anthropicUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;
  let openaiModelId = "";
  let openaiPkId = "";
  let anthropicModelId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Two mocks: the OpenAI-shaped one answers the Bridge path, the
    // Anthropic-shaped one answers the native `/v1/messages` passthrough.
    // A single mock cannot serve both — its canned body is path-agnostic,
    // so an Anthropic body on the chat route decodes as a 502.
    upstream = await startOpenAiUpstream();
    anthropicUpstream = await startOpenAiUpstream({
      nonStreamBody: ANTHROPIC_BODY,
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    // One ProviderKey carrying both features: templated static headers
    // plus a client-header allowlist mixing an exact name and a glob.
    const request = {
      default_headers: {
        "x-tenant-id": "${request.api_key.team_id}",
        "x-caller-key": "${request.api_key.name}",
        "x-corp-model": "${model.name}",
        "x-provider-key": "${provider_key.name}",
        "x-model-id": "${model.id}",
        "x-pk-id": "${provider_key.id}",
        "x-corp-request-id": "${request.id}",
        "x-corp-static": "static-value",
        // Same name as a header the client also sends — operator wins.
        "x-overlap": "from-operator",
      },
      forward_client_headers: [
        "anthropic-beta",
        "x-trace-*",
        "x-overlap",
      ],
    };

    const openaiPk = await seed.createProviderKey({
      display_name: "hdrctx-openai-pk",
      secret: PROVIDER_SECRET,
      api_base: `${upstream.baseUrl}/v1`,
      request,
    });
    const openaiModel = await seed.createModel({
      display_name: "hdrctx-openai-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: openaiPk.id,
    });
    openaiModelId = openaiModel.id;
    openaiPkId = openaiPk.id;

    const anthropicPk = await seed.createProviderKey({
      display_name: "hdrctx-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      secret: PROVIDER_SECRET,
      api_base: anthropicUpstream.baseUrl,
      request,
    });
    const anthropicModel = await seed.createModel({
