import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MetricSample,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// AIBP-Cloud#1403 (`upstream_protocol`) and #1404 (upstream prompt-cache
// token counters), asserted together because they answer the same question
// from two sides and share every label: which protocol served this traffic,
// and how much of its input came out of that upstream's prompt cache.
//
// The two cache-read counters exist because providers report cache hits
// under incompatible accounting rules, and this spec is where that is
// pinned against a real scrape:
//
//   OpenAI shape    `prompt_tokens_details.cached_tokens` is INSIDE
//                   `prompt_tokens` → `aibp_llm_cached_input_tokens_total`,
//                   and `aibp_llm_input_tokens_total` must not grow by it.
//   Anthropic shape `cache_read_input_tokens` / `cache_creation_input_tokens`
//                   sit BESIDE `input_tokens` → the two
//                   `aibp_llm_cache_*_input_tokens_total` counters, and
//                   `aibp_llm_total_tokens_total` folds them in (#1002).
//
// Every assertion is a delta across one request (see `harness/metrics.ts`):
// the suite drives readiness probes through the same app, so absolute
// counter values carry earlier traffic.

const CALLER_PLAINTEXT = "sk-upstream-proto-e2e";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const OPENAI_MODEL = "proto-openai-upstream";
const ANTHROPIC_MODEL = "proto-anthropic-upstream";

/**
 * The families that carry `inbound_protocol` and deliberately do NOT carry
 * `upstream_protocol`, mirroring `upstream_protocol_exempt_families` in
 * `crates/aibp-obs/src/metrics.rs` — where the reason for each one is
 * written at the metric's own definition. Both are counted at a point
 * where no upstream has been selected.
 */
const UPSTREAM_PROTOCOL_EXEMPT = new Set([
  "aibp_proxy_in_flight_requests",
  "aibp_proxy_request_body_limit_rejections_total",
]);

/** Collapse a histogram's `_bucket` / `_sum` / `_count` back to its family. */
function histogramFamily(name: string): string {
  for (const suffix of ["_bucket", "_sum", "_count"]) {
    if (name.endsWith(suffix)) return name.slice(0, -suffix.length);
  }
  return name;
}

// OpenAI-shape usage: `cached_tokens` is part of the 120 prompt tokens.
const OAI_PROMPT_TOKENS = 120;
const OAI_COMPLETION_TOKENS = 7;
const OAI_CACHED_TOKENS = 96;

// Anthropic-shape usage: the two cache counters are additional to the 40
// input tokens, never part of them.
const ANT_INPUT_TOKENS = 40;
const ANT_OUTPUT_TOKENS = 11;
const ANT_CACHE_READ_TOKENS = 800;
const ANT_CACHE_CREATION_TOKENS = 200;

function openAiBody(): unknown {
  return {
    id: "chatcmpl-proto-1",
    object: "chat.completion",
    created: 1,
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content: "cached hello" },
        finish_reason: "stop",
      },
    ],
    usage: {
      prompt_tokens: OAI_PROMPT_TOKENS,
      completion_tokens: OAI_COMPLETION_TOKENS,
      total_tokens: OAI_PROMPT_TOKENS + OAI_COMPLETION_TOKENS,
      prompt_tokens_details: { cached_tokens: OAI_CACHED_TOKENS },
    },
  };
}

function anthropicBody(): unknown {
  return {
    id: "msg_proto_1",
    type: "message",
    role: "assistant",
    content: [{ type: "text", text: "cached hello" }],
    model: "claude-3-5-haiku-20241022",
    stop_reason: "end_turn",
    usage: {
