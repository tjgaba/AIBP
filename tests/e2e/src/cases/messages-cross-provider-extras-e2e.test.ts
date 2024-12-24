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

// E2E: Anthropic Messages client → OpenAI-compatible upstream —
// Anthropic-only extras must not leak upstream (AIBP-Cloud#953).
//
// The cross-provider path preserves unknown Anthropic top-level fields
// in ChatFormat.extra, and the OpenAI bridge flattens extras into the
// upstream request body. Anthropic-only fields (`context_management`,
// `thinking`, `top_k`, …) reached the OpenAI/Azure upstream verbatim,
// which rejects them: 400 "Unknown parameter: 'context_management'".
//
// The gateway must translate what maps cleanly onto the OpenAI chat
// shape and drop the rest — never forward Anthropic-only fields.

// Every Anthropic-only /v1/messages field with no OpenAI equivalent,
// including newer SDK fields like context_management (the #953 trigger).
const ANTHROPIC_ONLY_FIELDS: Record<string, unknown> = {
  context_management: {
    edits: [{ type: "clear_tool_uses_20250919" }],
  },
  thinking: { type: "enabled", budget_tokens: 2048 },
  top_k: 40,
  mcp_servers: [
    { type: "url", url: "https://example.com/mcp", name: "example" },
  ],
  container: "container_abc",
  service_tier: "standard_only",
  betas: ["context-management-2025-06-27"],
  anthropic_version: "2023-06-01",
};

function expectNoAnthropicOnlyFields(sentBody: Record<string, unknown>) {
  for (const key of Object.keys(ANTHROPIC_ONLY_FIELDS)) {
    expect(sentBody[key], `\`${key}\` leaked to upstream`).toBeUndefined();
  }
}

const CALLER_PLAINTEXT = "sk-anth-extras-xprov-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("Anthropic Messages → OpenAI upstream: Anthropic-only extras are not forwarded (#953)", () => {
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
        id: "chatcmpl-extras-01",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "hello" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
      },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "anth-extras-xprov-pk",
      secret: "sk-openai-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "anth-extras-xprov",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["anth-extras-xprov"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

