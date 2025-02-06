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

// E2E: cache-counter pass-through on /v1/chat/completions usage (#542).
//
// Pre-fix the DP's response renderer copied only the canonical
// {prompt,completion,total}_tokens triplet and DROPPED the cache
// counters the upstream reported, so customers lost all prompt-cache
// visibility (cost transparency + billing-audit + cache tuning broken).
//
// The fix is the ecosystem-proven HYBRID:
//   - OpenAI upstream → emit `usage.prompt_tokens_details.cached_tokens`
//     (OpenAI-canonical nested shape) from the upstream's nested field
//   - DeepSeek upstream → BOTH normalize the native top-level
//     `prompt_cache_hit_tokens` into `prompt_tokens_details.cached_tokens`
//     AND pass the native `prompt_cache_hit_tokens` /
//     `prompt_cache_miss_tokens` through verbatim
//
// We assert against the raw response JSON (not the typed OpenAI SDK
// object) because the DeepSeek-native fields aren't on the SDK's typed
// surface — the wire body is what billing pipelines consume.
//
// References:
// - OpenAI usage object: https://platform.openai.com/docs/api-reference/chat/object
// - DeepSeek usage extension: https://api-docs.deepseek.com
// - Issue: api7/AIBP-Cloud#542 (+ #465)

const CALLER_PLAINTEXT = "sk-cache-counters-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

async function chatUsage(
  proxyUrl: string,
  model: string,
): Promise<Record<string, unknown>> {
  const res = await fetch(`${proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
    },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: "hello" }],
    }),
  });
  expect(res.status).toBe(200);
  const body = (await res.json()) as { usage?: Record<string, unknown> };
  return body.usage ?? {};
}

describe("usage cache-counter passthrough on /v1/chat/completions (#542)", () => {
  let app: SpawnedApp | undefined;
  let openaiUpstream: OpenAiUpstream | undefined;
  let deepseekUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // OpenAI-shape upstream: cache hit nested under prompt_tokens_details.
    openaiUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-oai-cache",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          { index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
        ],
        usage: {
          prompt_tokens: 1000,
          completion_tokens: 50,
          total_tokens: 1050,
          prompt_tokens_details: { cached_tokens: 800 },
        },
      },
    });

    // DeepSeek-shape upstream: cache counters at the top level of usage.
    deepseekUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-ds-cache",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "deepseek-chat",
        choices: [
          { index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
        ],
        usage: {
          prompt_tokens: 1000,
