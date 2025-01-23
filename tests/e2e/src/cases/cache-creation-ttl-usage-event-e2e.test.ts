import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  invokeChunk,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a prompt-cache write is reported on the usage event split by cache
// lifetime whenever the upstream reports the split, so a one-hour write can
// be priced at its own (higher) rate. `cache_creation_tokens` stays the
// total; `cache_creation_5m_tokens` / `cache_creation_1h_tokens` are its
// parts, and both are absent when the upstream reported no split.
//
// Every upstream that reports the split is covered, on each client protocol
// that reaches it: Anthropic's `usage.cache_creation` (direct, and Claude on
// Bedrock and Vertex AI through their own Messages routes), on the response
// body and on a stream's `message_start`; and Bedrock Converse's
// `usage.cacheDetails`, non-streamed and on ConverseStream's `metadata`.
//
// Reference:
//   - <https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching#1-hour-cache-duration>
//   - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_TokenUsage.html>
//   - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_CacheDetail.html>

const CALLER = "sk-cache-creation-ttl";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const LOGSTORE = "cache-ttl-store";

const UNCACHED_IN = 8;
const CACHE_READ = 900;
const WRITE_5M = 40;
const WRITE_1H = 260;
const CACHE_WRITE = WRITE_5M + WRITE_1H;

const ANTHROPIC = "ttl-anthropic";
const ANTHROPIC_NO_SPLIT = "ttl-anthropic-nosplit";
const ANTHROPIC_PARTIAL = "ttl-anthropic-partial";
const ANTHROPIC_UNCACHED = "ttl-anthropic-uncached";
const BEDROCK_CLAUDE = "ttl-bedrock-claude";
const VERTEX_CLAUDE = "ttl-vertex-claude";
const CONVERSE = "ttl-bedrock-nova";
const CONVERSE_PARTIAL = "ttl-bedrock-nova-partial";

// The model name an upstream sees tells it which split to report.
const NO_SPLIT_MARKER = "nosplit";
const PARTIAL_MARKER = "partial";
const UNCACHED_MARKER = "uncached";

// `split`: the parts add up to the write. `none`: no `cache_creation`.
// `partial`: the parts miss part of the write. `uncached`: nothing was
// written, and the breakdown is all zeros, as Anthropic sends it then.
type Split = "split" | "none" | "partial" | "uncached";

function splitFor(model: unknown): Split {
  const name = String(model);
  if (name.includes(NO_SPLIT_MARKER)) return "none";
  if (name.includes(PARTIAL_MARKER)) return "partial";
  if (name.includes(UNCACHED_MARKER)) return "uncached";
  return "split";
}

function anthropicUsage(split: Split, output: number): Record<string, unknown> {
  const parts: Record<Split, Record<string, unknown>> = {
    split: { cache_creation: { ephemeral_5m_input_tokens: WRITE_5M, ephemeral_1h_input_tokens: WRITE_1H } },
    none: {},
    partial: { cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: WRITE_1H } },
    uncached: { cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: 0 } },
  };
  return {
    input_tokens: UNCACHED_IN,
    output_tokens: output,
    cache_read_input_tokens: CACHE_READ,
    cache_creation_input_tokens: split === "uncached" ? 0 : CACHE_WRITE,
    ...parts[split],
  };
}

function anthropicReply(split: Split): Record<string, unknown> {
  return {
    id: "msg_ttl",
    type: "message",
    role: "assistant",
    model: "claude-sonnet-4-5-20250929",
    content: [{ type: "text", text: "ok" }],
    stop_reason: "end_turn",
    stop_sequence: null,
    usage: anthropicUsage(split, 2),
  };
}

function anthropicStream(split: Split): Array<Record<string, unknown>> {
  return [
    {
      type: "message_start",
      message: {
        id: "msg_ttl_stream",
