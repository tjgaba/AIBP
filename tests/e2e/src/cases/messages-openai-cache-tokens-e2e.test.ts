import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { gunzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#1405: `/v1/messages` in front of an
// OpenAI-compatible upstream that reports a prompt-cache hit.
//
// Pre-fix the hit was dropped on BOTH exits of the cross-protocol
// bridge — the Anthropic `usage` handed to the client, and the
// UsageEvent that drives Logs / billing — so an operator saw the full
// 68k prompt billed at the uncached rate and had no cache detail to
// reconcile against the provider's own bill. Worse, the absence read
// as "the provider never cached", which is unfalsifiable from the
// dashboard.
//
// The two exits carry the SAME facts in DIFFERENT shapes, and that is
// the whole point of the fix:
//
//   client (Anthropic semantics: input excludes cache)
//     input_tokens            = P - C
//     cache_read_input_tokens = C
//
//   UsageEvent (upstream's own OpenAI semantics: cached ⊂ prompt)
//     prompt_tokens           = P
//     cached_prompt_tokens    = C
//
// Keeping the UsageEvent in the upstream's shape is what makes the same
// upstream call bill identically whichever inbound protocol addressed
// it, and it is the shape cp-api's pricing split expects (it charges
// `prompt - cached` at the prompt rate and `cached` at the cache-read
// rate, and rejects an event whose `cached` exceeds its `prompt`).
//
// The UsageEvent is observed through a mock Datadog intake — the DP's
// only e2e-reachable surface that carries the full event, since the
// OTLP span attributes stop at input/output tokens and the cache
// counters have no Prometheus metric of their own yet (#1404).
//
// Reporter's numbers: MiniMax M3 behind an OpenAI-compatible provider,
// addressed by the Claude CLI.
// https://platform.minimax.io/docs/api-reference/text-prompt-caching

const CALLER_PLAINTEXT = "sk-messages-cache-tokens-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const PROMPT_TOKENS = 68_274;
const CACHED_TOKENS = 60_000;
const COMPLETION_TOKENS = 497;
const UNCACHED_TOKENS = PROMPT_TOKENS - CACHED_TOKENS;

const CREDENTIAL_REF = "e2e";
const DD_API_KEY = "dd-cache-tokens-test-key";
const INTAKE_PATH = "/api/v2/logs";

const NON_STREAM_MODEL = "cache-tokens-nonstream";
const STREAM_MODEL = "cache-tokens-stream";

const USAGE = {
  prompt_tokens: PROMPT_TOKENS,
  completion_tokens: COMPLETION_TOKENS,
  total_tokens: PROMPT_TOKENS + COMPLETION_TOKENS,
  prompt_tokens_details: { cached_tokens: CACHED_TOKENS },
};

const NON_STREAM_BODY = {
  id: "chatcmpl-cache-test",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "MiniMax-M3",
  choices: [
    { index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
  ],
  usage: USAGE,
};

function chunk(json: Record<string, unknown>): string {
  return JSON.stringify({
    id: "chatcmpl-cache-test",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "MiniMax-M3",
    ...json,
  });
}

// OpenAI's real `include_usage` shape: the usage-only frame lands AFTER
// the stop chunk, so the cache hit is only knowable at stream close.
const STREAM_EVENTS = [
  chunk({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: { content: "ok" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
  chunk({ choices: [], usage: USAGE }),
  "[DONE]",
];

interface CapturedLog {
  path: string;
  logs: Record<string, unknown>[];
  /** Set when the intake body did not decode as gzipped JSON. */
  decodeError?: string;
}

interface MockDatadog {
  site: string;
  requests: CapturedLog[];
  close(): Promise<void>;
