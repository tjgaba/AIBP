import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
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

const execFileP = promisify(execFile);

// The three ways a request sets no reasoning effort at all. Every one of
// them takes the mapping's `""` entry.
const NO_EFFORT_CARRIERS: Record<string, unknown>[] = [
  {},
  { reasoning_effort: null },
  { reasoning_effort: "" },
];

const API_KEY = "sk-effort-mapping";
const KEY_HASH = createHash("sha256").update(API_KEY).digest("hex");

const chatResponse = {
  id: "chatcmpl-effort-map",
  object: "chat.completion",
  created: 1,
  model: "upstream-model",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "ok" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
};

const anthropicResponse = {
  id: "msg_effort_map",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "ok" }],
  model: "upstream-model",
  stop_reason: "end_turn",
  usage: { input_tokens: 2, output_tokens: 1 },
};

const openaiStreamEvents = [
  JSON.stringify({
    id: "chatcmpl-effort-stream",
    object: "chat.completion.chunk",
    model: "upstream-model",
    choices: [
      {
        index: 0,
        delta: { role: "assistant", content: "ok" },
        finish_reason: null,
      },
    ],
  }),
  JSON.stringify({
    id: "chatcmpl-effort-stream",
    object: "chat.completion.chunk",
    model: "upstream-model",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
  }),
  "[DONE]",
];

const anthropicStreamEvents = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_effort_stream",
      role: "assistant",
      content: [],
      model: "upstream-model",
      stop_reason: null,
      usage: { input_tokens: 2, output_tokens: 1 },
    },
  }),
  JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "ok" },
  }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({
    type: "message_delta",
    delta: { stop_reason: "end_turn" },
    usage: { output_tokens: 1 },
  }),
  JSON.stringify({ type: "message_stop" }),
];

describe("direct-model effort mapping", () => {
  let app: SpawnedApp | undefined;
  let openai: OpenAiUpstream | undefined;
  let anthropic: OpenAiUpstream | undefined;
  let openaiStream: OpenAiUpstream | undefined;
  let anthropicStream: OpenAiUpstream | undefined;
  let ensembleStream: OpenAiUpstream | undefined;
  let tokensOpenai: OpenAiUpstream | undefined;
  let tokensAnthropic: OpenAiUpstream | undefined;
  let tokensCount: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    openai = await startOpenAiUpstream({ nonStreamBody: chatResponse });
    anthropic = await startOpenAiUpstream({
      scriptedResponses: [
        { nonStreamBody: anthropicResponse },
        { nonStreamBody: anthropicResponse },
        { nonStreamBody: anthropicResponse },
        { nonStreamBody: { input_tokens: 3 } },
      ],
    });
    openaiStream = await startOpenAiUpstream({
      streamEvents: openaiStreamEvents,
    });
    anthropicStream = await startOpenAiUpstream({
      streamEvents: anthropicStreamEvents,
    });
    ensembleStream = await startOpenAiUpstream({
      scriptedResponses: [
        { nonStreamBody: chatResponse },
        { streamEvents: openaiStreamEvents },
      ],
    });
    // The reserved-token models get upstreams of their own: the ones above
    // answer from a fixed script, so an extra request would run off its end.
    tokensOpenai = await startOpenAiUpstream({ nonStreamBody: chatResponse });
    tokensAnthropic = await startOpenAiUpstream({
      nonStreamBody: anthropicResponse,
    });
    tokensCount = await startOpenAiUpstream({
      nonStreamBody: { input_tokens: 3 },
    });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const openaiKey = await seed.createProviderKey({
      display_name: "effort-map-openai-key",
      secret: "sk-openai-mock",
      api_base: `${openai.baseUrl}/v1`,
    });
    const anthropicKey = await seed.createProviderKey({
      display_name: "effort-map-anthropic-key",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-anthropic-mock",
      api_base: anthropic.baseUrl,
    });
    const openaiStreamKey = await seed.createProviderKey({
      display_name: "effort-map-openai-stream-key",
      secret: "sk-openai-stream-mock",
      api_base: `${openaiStream.baseUrl}/v1`,
    });
    const anthropicStreamKey = await seed.createProviderKey({
      display_name: "effort-map-anthropic-stream-key",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-anthropic-stream-mock",
      api_base: anthropicStream.baseUrl,
    });
    const ensembleStreamKey = await seed.createProviderKey({
      display_name: "effort-map-ensemble-stream-key",
      secret: "sk-ensemble-stream-mock",
      api_base: `${ensembleStream.baseUrl}/v1`,
    });
    const tokensOpenaiKey = await seed.createProviderKey({
      display_name: "effort-map-tokens-openai-key",
      secret: "sk-tokens-openai-mock",
      api_base: `${tokensOpenai.baseUrl}/v1`,
    });
    const tokensAnthropicKey = await seed.createProviderKey({
      display_name: "effort-map-tokens-anthropic-key",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-tokens-anthropic-mock",
      api_base: tokensAnthropic.baseUrl,
    });
    const tokensCountKey = await seed.createProviderKey({
      display_name: "effort-map-tokens-count-key",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-tokens-count-mock",
      api_base: tokensCount.baseUrl,
    });

    const mapping = { medium: "high", high: "max" };
    await seed.createModel({
      display_name: "effort-map-openai",
      provider: "openai",
      model_name: "glm-openai-wire",
      provider_key_id: openaiKey.id,
      effort_mapping: mapping,
    });
    await seed.createModel({
      display_name: "effort-map-openai-stream",
      provider: "openai",
      model_name: "glm-openai-stream-wire",
      provider_key_id: openaiStreamKey.id,
      effort_mapping: mapping,
    });
    await seed.createModel({
      display_name: "effort-map-anthropic-stream",
      provider: "anthropic",
      model_name: "glm-anthropic-stream-wire",
      provider_key_id: anthropicStreamKey.id,
      effort_mapping: mapping,
    });
    await seed.createModel({
      display_name: "effort-map-anthropic",
      provider: "anthropic",
      model_name: "glm-anthropic-wire",
      provider_key_id: anthropicKey.id,
      effort_mapping: mapping,
    });
    await seed.createModel({
      display_name: "effort-map-ensemble-panel",
      provider: "openai",
      model_name: "glm-ensemble-panel-wire",
      provider_key_id: openaiKey.id,
      effort_mapping: mapping,
    });
    await seed.createModel({
      display_name: "effort-map-ensemble-judge",
      provider: "openai",
      model_name: "glm-ensemble-judge-wire",
      provider_key_id: openaiKey.id,
      effort_mapping: { medium: "max" },
    });
    await seed.createModel({
      display_name: "effort-map-ensemble",
      ensemble: {
        panel: [{ model: "effort-map-ensemble-panel" }],
        judge: { model: "effort-map-ensemble-judge" },
        min_responses: 1,
      },
    });
    await seed.createModel({
      display_name: "effort-map-ensemble-stream-panel",
      provider: "openai",
      model_name: "glm-ensemble-stream-panel-wire",
      provider_key_id: ensembleStreamKey.id,
      effort_mapping: mapping,
    });
    await seed.createModel({
      display_name: "effort-map-ensemble-stream-judge",
      provider: "openai",
      model_name: "glm-ensemble-stream-judge-wire",
      provider_key_id: ensembleStreamKey.id,
      effort_mapping: { medium: "max" },
    });
    await seed.createModel({
      display_name: "effort-map-ensemble-stream",
      ensemble: {
        panel: [{ model: "effort-map-ensemble-stream-panel" }],
        judge: { model: "effort-map-ensemble-stream-judge" },
        min_responses: 1,
      },
    });
    // One map carrying all three reserved entries: add `high` when the
    // request sets no effort, drop the field for `medium`, and catch every
    // other value with `*`.
    const tokens = { "": "high", medium: null, "*": "low" };
    await seed.createModel({
      display_name: "effort-tokens-openai",
      provider: "openai",
      model_name: "glm-tokens-openai-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: tokens,
    });
    await seed.createModel({
      display_name: "effort-tokens-star",
      provider: "openai",
      model_name: "glm-tokens-star-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: { "*": "low" },
    });
    await seed.createModel({
      display_name: "effort-tokens-anthropic",
      provider: "anthropic",
      model_name: "glm-tokens-anthropic-wire",
      provider_key_id: tokensAnthropicKey.id,
      effort_mapping: tokens,
    });
    await seed.createModel({
      display_name: "effort-tokens-count",
      provider: "anthropic",
      model_name: "glm-tokens-count-wire",
      provider_key_id: tokensCountKey.id,
      effort_mapping: tokens,
    });
    // An ensemble whose judge carries the not-set entry: `judge_request`
    // copies the caller's effort only when there is one, so a caller that
    // sets none leaves the judge request for the `""` entry to fill.
    await seed.createModel({
      display_name: "effort-tokens-strip",
      provider: "openai",
      model_name: "glm-tokens-strip-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: { "*": null, medium: "high" },
    });
    // Claude Code sends `thinking` on every request and states an effort
    // only when its user picked one, so these models exercise a request
    // whose only reasoning control is the block. Each maps the not-set
    // entry to a tier the bridge would never derive from `thinking` on
    // its own, so the assertion fails if the injection stops happening.
    await seed.createModel({
      display_name: "effort-thinking-low",
      provider: "openai",
      model_name: "glm-thinking-low-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: { "": "low" },
    });
    await seed.createModel({
      display_name: "effort-thinking-minimal",
      provider: "openai",
      model_name: "glm-thinking-minimal-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: { "": "minimal" },
    });
    await seed.createModel({
      display_name: "effort-thinking-drop-exact",
      provider: "openai",
      model_name: "glm-thinking-drop-exact-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: { high: null },
    });
    await seed.createModel({
      display_name: "effort-thinking-drop-star",
      provider: "openai",
      model_name: "glm-thinking-drop-star-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: { "*": null },
    });
    // Every kind of write one map can perform, so the `disabled` cells
    // can show each of them being skipped: the not-set entry, an exact
    // rewrite, a wildcard rewrite — and a removal, which still applies.
    await seed.createModel({
      display_name: "effort-thinking-disabled",
      provider: "anthropic",
      model_name: "glm-thinking-disabled-wire",
      provider_key_id: tokensAnthropicKey.id,
      effort_mapping: { "": "low", medium: "max", "*": "xhigh", low: null },
    });
    await seed.createModel({
      display_name: "effort-thinking-passthrough",
      provider: "anthropic",
      model_name: "glm-thinking-passthrough-wire",
      provider_key_id: tokensAnthropicKey.id,
      effort_mapping: { "": "low", high: null },
    });
    await seed.createModel({
      display_name: "effort-tokens-panel",
      provider: "openai",
      model_name: "glm-tokens-panel-wire",
      provider_key_id: tokensOpenaiKey.id,
    });
    await seed.createModel({
      display_name: "effort-tokens-judge",
      provider: "openai",
      model_name: "glm-tokens-judge-wire",
      provider_key_id: tokensOpenaiKey.id,
      effort_mapping: { "": "high" },
    });
    await seed.createModel({
      display_name: "effort-tokens-ensemble",
      ensemble: {
        panel: [{ model: "effort-tokens-panel" }],
        judge: { model: "effort-tokens-judge" },
        min_responses: 1,
      },
    });
    await seed.createModel({
      display_name: "effort-map-group",
      routing: {
        strategy: "failover",
        targets: [{ model: "effort-map-openai" }],
      },
    });

    // The caller key is seeded last, so successful authentication implies
    // every model and provider key above has reached the snapshot.
    await seed.createApiKey({
      key_hash: KEY_HASH,
      allowed_models: [
        "effort-map-openai",
        "effort-map-anthropic",
        "effort-map-openai-stream",
        "effort-map-anthropic-stream",
        "effort-map-ensemble",
        "effort-map-ensemble-stream",
        "effort-map-group",
        "effort-tokens-openai",
        "effort-tokens-star",
        "effort-tokens-anthropic",
        "effort-tokens-count",
        "effort-tokens-ensemble",
        "effort-tokens-strip",
        "effort-thinking-low",
        "effort-thinking-minimal",
        "effort-thinking-drop-exact",
        "effort-thinking-drop-star",
        "effort-thinking-passthrough",
        "effort-thinking-disabled",
      ],
    });
    const proxy = new ProxyClient(app.proxyUrl, API_KEY);
    await waitConfigPropagation(
      async () => (await proxy.listModels()).status === 200,
    );
  });

  afterAll(async () => {
    await app?.exit();
    await openai?.close();
    await anthropic?.close();
    await openaiStream?.close();
    await anthropicStream?.close();
    await ensembleStream?.close();
    await tokensOpenai?.close();
    await tokensAnthropic?.close();
    await tokensCount?.close();
  });

  async function post(
    path: string,
    body: Record<string, unknown>,
