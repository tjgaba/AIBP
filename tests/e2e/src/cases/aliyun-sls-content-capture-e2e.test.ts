import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogstore,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Content-capture e2e (AIBP-Cloud#687): a `content_mode = full` aliyun_sls
// exporter captures the request prompt + assembled response into its logstore,
// while a `metadata_only` exporter on the same DP receives metadata only. This
// pins the per-exporter content gating end-to-end through the real binary, and
// proves the captured content actually reaches SLS (decompressed + searched).
//
// We mark the request and the mock upstream's response with unique tokens, then
// lz4-decompress each captured PutLogs body and assert which tokens appear.

const CALLER_PLAINTEXT = "sk-content-capture-caller-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-content-capture";

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const FULL_LOGSTORE = "full-events";
const META_LOGSTORE = "meta-events";

// Unique tokens planted in the request + the mock upstream response. The DP
// captures the prompt (request body, carrying PROMPT_TOKEN) and the assembled
// response (assistant content, carrying RESPONSE_TOKEN).
const PROMPT_TOKEN = "prompt-tok-9f3a2b";
const RESPONSE_TOKEN = "response-tok-7c1d8e";
// Separate tokens for the streaming path: the response is assembled across SSE
// delta chunks rather than read from a single body.
const STREAM_PROMPT_TOKEN = "stream-prompt-tok-3e8a11";
const STREAM_RESPONSE_TOKEN = "stream-response-tok-b22f70";
// Tokens for the Anthropic /v1/messages streaming path (cross-provider: an
// Anthropic-shape request streamed off an OpenAI upstream).
const ANTHROPIC_PROMPT_TOKEN = "anthropic-prompt-tok-5d1f9c";
const ANTHROPIC_RESPONSE_TOKEN = "anthropic-response-tok-a4e823";

async function seedRouting(
  seed: SeedClient,
  upstream: OpenAiUpstream,
  streamUpstream: OpenAiUpstream,
  messagesUpstream: OpenAiUpstream,
) {
  const pk = await seed.createProviderKey({
    display_name: "content-capture-pk",
    secret: PROVIDER_SECRET,
    api_base: `${upstream.baseUrl}/v1`,
  });
  await seed.createModel({
    display_name: "content-capture-model",
    provider: "openai",
    model_name: "gpt-4o-mini",
    provider_key_id: pk.id,
  });
  const streamPk = await seed.createProviderKey({
    display_name: "content-capture-stream-pk",
    secret: PROVIDER_SECRET,
    api_base: `${streamUpstream.baseUrl}/v1`,
  });
  await seed.createModel({
    display_name: "content-capture-stream-model",
    provider: "openai",
    model_name: "gpt-4o-mini",
    provider_key_id: streamPk.id,
  });
  const msgPk = await seed.createProviderKey({
    display_name: "content-capture-messages-pk",
    secret: PROVIDER_SECRET,
    api_base: `${messagesUpstream.baseUrl}/v1`,
  });
  await seed.createModel({
    display_name: "content-capture-messages-model",
    provider: "openai",
    model_name: "gpt-4o-mini",
    provider_key_id: msgPk.id,
  });
  await seed.createApiKey({
    key_hash: CALLER_KEY_HASH,
    allowed_models: [
      "content-capture-model",
      "content-capture-stream-model",
      "content-capture-messages-model",
    ],
  });
}

/** Streaming Anthropic /v1/messages request (cross-provider off an OpenAI upstream). */
async function messagesStream(app: SpawnedApp): Promise<string> {
  const res = await fetch(`${app.proxyUrl}/v1/messages`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
