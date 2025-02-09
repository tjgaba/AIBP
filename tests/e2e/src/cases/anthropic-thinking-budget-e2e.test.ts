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

// E2E: an OpenAI-shape reasoning effort sent to a Claude family that
// rejects `output_config.effort` becomes a thinking budget, on every
// bridge that carries it into an Anthropic body.
//
// Haiku 4.5, Sonnet 4.5 and every earlier Claude answer
// `output_config.effort` with a 400 ("This model does not support the
// effort parameter"). Those families take
// `thinking: {type: enabled, budget_tokens}`, and Anthropic requires
// `max_tokens` above the budget. Every model that accepts effort keeps
// receiving exactly the body it received before.
//
// Assertions read what the mock upstream received: Anthropic's own
// API, Bedrock `/invoke` and `/converse-stream`, and Vertex
// `:rawPredict` all build their body from the same translation.

const CALLER_PLAINTEXT = "sk-thinking-budget-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const ANTHROPIC_MESSAGE = {
  id: "msg_budget_01",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "hello" }],
  model: "claude-sonnet-4-5",
  stop_reason: "end_turn",
  usage: { input_tokens: 5, output_tokens: 4 },
};

describe("reasoning effort → Claude families without effort support: thinking budget on every Anthropic-body bridge", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({ nonStreamBody: ANTHROPIC_MESSAGE });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const anthropicPk = await seed.createProviderKey({
      display_name: "budget-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-ant-mock",
      api_base: upstream.baseUrl,
    });
    for (const [alias, name] of [
      ["budget-sonnet", "claude-sonnet-4-5"],
      ["budget-haiku", "claude-haiku-4-5-20251001"],
      ["budget-sonnet-37", "claude-3-7-sonnet-20250219"],
      ["effort-opus-45", "claude-opus-4-5"],
      ["effort-sonnet-46", "claude-sonnet-4-6"],
      ["effort-unversioned", "glm-4.6"],
    ]) {
      await seed.createModel({
        display_name: alias,
        provider: "anthropic",
        model_name: name,
        provider_key_id: anthropicPk.id,
      });
    }

    // `/v1/messages` and `/v1/messages/count_tokens` carry no OpenAI
    // effort; an operator effort mapping is what injects one there.
    for (const [alias, name] of [
      ["mapped-sonnet-45", "claude-sonnet-4-5"],
      ["mapped-opus-45", "claude-opus-4-5"],
      ["mapped-sonnet-46", "claude-sonnet-4-6"],
    ]) {
      await seed.createModel({
        display_name: alias,
        provider: "anthropic",
        model_name: name,
        provider_key_id: anthropicPk.id,
        effort_mapping: { "": "high" },
      });
    }

    const bedrockPk = await seed.createProviderKey({
      display_name: "budget-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      secret: JSON.stringify({
        access_key_id: "AKIA-budget-e2e",
        secret_access_key: "sk-budget-e2e",
        region: "us-west-2",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "budget-bedrock",
      provider: "bedrock",
      model_name: "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
      provider_key_id: bedrockPk.id,
    });

    const vertexPk = await seed.createProviderKey({
      display_name: "budget-vertex-pk",
      provider: "google",
      adapter: "vertex",
      secret: JSON.stringify({
        access_token: "ya29.budget-e2e",
        project: "proj-e2e",
        region: "us-east5",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "budget-vertex",
      provider: "google",
      model_name: "claude-sonnet-4-5@20250929",
      provider_key_id: vertexPk.id,
    });

    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      if (res.status !== 200) {
        await res.text();
        return false;
      }
      const body = (await res.json()) as { data?: Array<{ id?: string }> };
      return (body.data ?? []).some((m) => m.id === "budget-vertex");
    });
  });
