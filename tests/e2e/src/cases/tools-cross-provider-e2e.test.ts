import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: tool / function calling cross-provider translation. Per
// gateway docs `docs/api-proxy.md` §6 outbound-axis table:
//
//   > Anthropic | /v1/messages | /v1/chat/completions (full translation)
//   > | The Hub maps content blocks ↔ messages, **tool_use ↔ tool_calls**,
//   > | system extraction, cache_control passthrough, stop_reason
//   > | normalisation
//
// User journey: a caller using the OpenAI SDK targets a Model whose
// provider is `anthropic`. The caller passes OpenAI-shape `tools`
// in the request. The gateway must:
//
//   1. Translate OpenAI `tools` → Anthropic `tools` on the way out
//      (`function.name/description/parameters` → `name/description/
//      input_schema`).
//   2. Translate Anthropic `content: [{type: "tool_use", id, name,
//      input}]` → OpenAI `tool_calls: [{id, type: "function",
//      function: {name, arguments}}]` on the way back.
//   3. Translate Anthropic `stop_reason: "tool_use"` → OpenAI
//      `finish_reason: "tool_calls"`.
//
// This is the cornerstone of agent-style workflows: every modern
// agent framework (LangChain, LlamaIndex, Vercel AI SDK, etc.)
// drives tool dispatch via the OpenAI tool-call shape, so a
// regression here breaks every agent built on top of an
// Anthropic-backed gateway Model.
//
// Prior to this file, the gateway had **zero** e2e coverage on
// cross-provider tool translation — only Rust unit tests at the
// translator level.
//
// References:
// - OpenAI Chat Completions tools spec
//   <https://platform.openai.com/docs/api-reference/chat/create#chat-create-tools>
// - Anthropic Messages tools spec
//   <https://docs.anthropic.com/en/api/messages#parameter-tools>
// - Gateway's own translation contract: `docs/api-proxy.md` §6

const CALLER_PLAINTEXT = "sk-tools-xprov-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("tools cross-provider e2e: OpenAI tools → Anthropic upstream tool_use → OpenAI tool_calls back", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Mock Anthropic upstream returns a Messages-shape response
    // where the assistant chose to call `get_weather`. The body
    // shape mirrors Anthropic's documented tool_use response per
    // <https://docs.anthropic.com/en/api/messages#example-of-tool-use>.
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "msg_tool_use_01",
        type: "message",
        role: "assistant",
        model: "claude-3-5-sonnet-20241022",
        content: [
          {
            type: "tool_use",
            id: "toolu_xprov_01",
            name: "get_weather",
            input: { location: "San Francisco, CA", unit: "celsius" },
          },
        ],
        stop_reason: "tool_use",
        usage: { input_tokens: 12, output_tokens: 8 },
      },
    });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Anthropic api_base = bare host; bridge composes /v1/messages
    // (mirrors anthropic-upstream-e2e convention).
    const pk = await seed.createProviderKey({
      display_name: "tools-xprov-pk",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-ant-mock",
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "tools-xprov",
