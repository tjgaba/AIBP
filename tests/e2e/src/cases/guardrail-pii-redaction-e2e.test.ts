import { createHash, randomUUID } from "node:crypto";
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

// E2E: `kind: "pii"` guardrail (#932 / AIBP-Cloud#932) — in-process
// sensitive-data detection with per-detector `mask` / `block` actions.
//
// - mask on the REQUEST: the caller's prompt PII is rewritten to
//   [<DETECTOR>_REDACTED] before it reaches the upstream (verified via the
//   mock upstream's received body).
// - mask on the RESPONSE (non-streaming + streaming): the model's reply is
//   rewritten before it reaches the caller; the streaming case splits the
//   value across chunk boundaries to pin the channel-reassembly path.
// - block: a block-action detector rejects with the standard 422
//   content_filter envelope, and the matched value never appears in it.
//
// Detector values below are synthetic: the china_id_card sample is the
// canonical ISO 7064 documentation example, the bank card is the classic
// Luhn test number.

const CALLER = "sk-pii-e2e-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const EMAIL = "alice@example.com";
const CN_ID = "11010519491231002X"; // valid ISO 7064 MOD 11-2 check digit
const CARD = "4111111111111111"; // passes Luhn

describe("pii guardrail e2e: mask + block on request and response", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Non-streaming upstream: echoes a reply CONTAINING an email, so the
    // output mask has something to rewrite.
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-pii",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: `you can reach the customer at ${EMAIL} today`,
            },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 8, total_tokens: 13 },
      },
    });

    // Streaming upstream: the SAME email split across two delta chunks —
    // per-chunk masking would miss it; only the hold-back channel
    // reassembly catches the span.
    streamUpstream = await startOpenAiUpstream({
      streamEvents: [
        '{"id":"strm-pii","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
        '{"id":"strm-pii","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"mail alice@exam"},"finish_reason":null}]}',
        '{"id":"strm-pii","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"ple.com now"},"finish_reason":null}]}',
        '{"id":"strm-pii","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        "[DONE]",
      ],
      eventDelayMs: 20,
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "pii-e2e-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "pii-e2e",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: hash(CALLER),
      allowed_models: ["pii-e2e"],
    });

    const streamPk = await seed.createProviderKey({
      display_name: "pii-stream-e2e-pk",
      secret: "sk-mock",
      api_base: `${streamUpstream.baseUrl}/v1`,
    });
