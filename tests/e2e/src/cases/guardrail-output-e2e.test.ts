import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: keyword guardrail blocks the assistant's *output* when it
// contains the forbidden pattern. The existing guardrail-keyword-e2e
// covers `hook_point: "input"`; this case covers the symmetric
// `hook_point: "output"` user journey, which is the more
// interesting safety surface — input filtering only stops users from
// asking for forbidden content; output filtering is what stops the
// model from disclosing it (e.g. trained-in PII, jailbreak responses,
// off-policy text the model produced for an innocent-looking prompt).
//
// Reference:
// - OpenAI Chat Completions API spec
//   <https://platform.openai.com/docs/api-reference/chat/create>
// - OpenAI / Azure content-filter convention for the
//   `error.type: "content_filter"` envelope value
//   <https://learn.microsoft.com/azure/ai-services/openai/concepts/content-filter>

const CALLER_PLAINTEXT = "sk-gr-out-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FORBIDDEN_WORD = "leakedsecret";

describe("output guardrail e2e: model-emitted forbidden text is blocked before reaching caller", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Mock upstream emits an OpenAI-shape completion that CONTAINS
    // the forbidden word. The caller's prompt is innocent; the
    // forbidden content originates from the model's response — that's
    // exactly the case input-only guardrails miss.
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-leak",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: `Sure, here it is: ${FORBIDDEN_WORD}.`,
            },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 8, total_tokens: 13 },
      },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "gr-out-e2e-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "gr-out-e2e",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["gr-out-e2e"],
    });
    // Output guardrail: runs against the assistant's response after
    // the upstream call returns, before relay to the caller.
    await seed.createGuardrail({
      name: "gr-out-e2e-keyword",
      enabled: true,
      hook_point: "output",
      kind: "keyword",
      patterns: [{ kind: "literal", value: FORBIDDEN_WORD }],
    });

    // Per #204: a parallel streaming-shaped upstream + Model so the
    // streaming-block test below shares the guardrail policy (env-wide
    // by default) with the non-streaming case. The two Models' provider
    // keys point at different upstreams so the streaming wire shape
    // and the non-streaming wire shape don't interfere.
    streamUpstream = await startOpenAiUpstream({
      streamEvents: [
        '{"id":"strm-leak","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
        // Chunk 2 carries the forbidden literal embedded in a longer
        // assistant message; the buffer-then-check at end-of-stream
        // accumulates the full text and the keyword guardrail matches.
        `{"id":"strm-leak","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"sure here it is: ${FORBIDDEN_WORD}"},"finish_reason":null}]}`,
        '{"id":"strm-leak","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        "[DONE]",
      ],
      eventDelayMs: 50,
    });
    const streamPk = await seed.createProviderKey({
      display_name: "gr-out-stream-e2e-pk",
      secret: "sk-mock",
      api_base: `${streamUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "gr-out-stream-e2e",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: streamPk.id,
    });
    // Add the streaming Model alias to the existing caller's allow-list.
    await seed.createApiKey({
      key_hash: createHash("sha256")
        .update(`${CALLER_PLAINTEXT}-stream`)
        .digest("hex"),
      allowed_models: ["gr-out-stream-e2e"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await streamUpstream?.close();
  });

