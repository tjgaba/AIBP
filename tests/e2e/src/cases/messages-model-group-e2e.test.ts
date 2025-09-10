import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for ai-gateway#471: a Model Group (routing model) accessed via
// /v1/messages used to 400 with
//   model "<MG>" has no provider_key_id (routing models can't be dispatched directly)
// because the Anthropic Messages handler dispatched the virtual model
// directly instead of walking `routing.targets` like
// /v1/chat/completions does.
//
// The customer's group mixed an Anthropic and an OpenAI provider, so
// these tests exercise both per-target dispatch paths through
// /v1/messages — Anthropic passthrough and cross-provider translation —
// plus cross-protocol failover.
//
// The mock-upstream harness is path-agnostic: `startOpenAiUpstream`
// doubles as the Anthropic mock when fed an Anthropic-shaped
// `nonStreamBody`, and the Anthropic bridge appends `/v1/messages` to
// the api_base on its own.

const CALLER_PLAINTEXT = "sk-mg-messages-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function openAiChatBody(content: string) {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  };
}

function anthropicMessageBody(text: string) {
  return {
    id: `msg_${text}`,
    type: "message",
    role: "assistant",
    content: [{ type: "text", text }],
    model: "claude-3-5-haiku-20241022",
    stop_reason: "end_turn",
    usage: { input_tokens: 5, output_tokens: 4 },
  };
}

type MessagesResult = {
  status: number;
  body: {
    type?: string;
    content?: Array<{ type?: string; text?: string }>;
    error?: { message?: string };
  };
};

describe("model group via passthrough endpoints e2e (#471)", () => {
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

  async function createOpenAiModel(
    displayName: string,
    upstream: OpenAiUpstream,
  ): Promise<void> {
    if (!seed) throw new Error("seed client not initialized");
    const pk = await seed.createProviderKey({
      display_name: `${displayName}-pk`,
      secret: "sk-openai-mock",
      // OpenAI bridge convention: host + /v1.
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: displayName,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
  }

  async function createAnthropicModel(
    displayName: string,
    upstream: OpenAiUpstream,
  ): Promise<void> {
    if (!seed) throw new Error("seed client not initialized");
    const pk = await seed.createProviderKey({
      display_name: `${displayName}-pk`,
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-ant-mock",
      // Anthropic bridge appends /v1/messages, so point at the bare host.
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: displayName,
      provider: "anthropic",
      model_name: "claude-3-5-haiku-20241022",
      provider_key_id: pk.id,
    });
  }
