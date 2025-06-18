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

// E2E: Anthropic Messages client → OpenAI-compatible upstream — tool
// translation (#236).
//
// When a caller sends an Anthropic Messages request (`POST /v1/messages`)
// with `tools` and `tool_choice`, and the upstream Model is
// OpenAI-compatible, the gateway must:
//
//   1. Translate Anthropic `tools` → OpenAI `tools` on the way out
//      (`{name, description, input_schema}` → `{type:"function",
//       function:{name, description, parameters}}`).
//   2. Translate Anthropic `tool_choice` → OpenAI `tool_choice`
//      (`{type:"any"}` → `"required"`, etc.).
//   3. Translate OpenAI `tool_calls` in the response back to Anthropic
//      `content: [{type:"tool_use", …}]` on the way back.
//
// Prior to this fix (#236), tools/tool_choice were passed through
// verbatim in Anthropic shape, which OpenAI upstreams silently ignore
// or reject.

const CALLER_PLAINTEXT = "sk-anth-tools-xprov-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("Anthropic Messages client → OpenAI upstream: tools translation (#236)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Mock OpenAI upstream returns a tool_calls response.
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-tool-01",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o",
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: null,
              tool_calls: [
                {
                  id: "call_abc123",
                  type: "function",
                  function: {
                    name: "get_time",
                    arguments: '{"timezone":"UTC"}',
                  },
                },
              ],
            },
            finish_reason: "tool_calls",
          },
        ],
        usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
      },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "anth-tools-xprov-pk",
      secret: "sk-openai-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "anth-tools-xprov",
      provider: "openai",
      model_name: "gpt-4o",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["anth-tools-xprov"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("Anthropic tools/tool_choice translate to OpenAI shape on upstream request", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    // Wait for config propagation using a simple probe via /v1/messages
    await waitConfigPropagation(async () => {
      try {
        const res = await fetch(`${app!.proxyUrl}/v1/messages`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-api-key": CALLER_PLAINTEXT,
          },
          body: JSON.stringify({
            model: "anth-tools-xprov",
            max_tokens: 100,
            messages: [{ role: "user", content: "probe" }],
          }),
        });
        return res.ok;
      } catch {
        return false;
      }
    });

    const baseline = upstream.receivedRequests.length;

    // Send Anthropic-shaped request with tools + tool_choice
    const res = await fetch(`${app.proxyUrl}/v1/messages`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": CALLER_PLAINTEXT,
      },
      body: JSON.stringify({
        model: "anth-tools-xprov",
        max_tokens: 200,
        tools: [
          {
            name: "get_time",
            description: "Get the current time",
            input_schema: {
              type: "object",
