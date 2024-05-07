import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#1447: an OpenAI-protocol client in front of an
// Anthropic-protocol upstream.
//
// A gateway that speaks several protocols stores usage in whichever
// accounting shape the UPSTREAM reported, and the two shapes disagree on
// exactly one thing — whether the cache counters live inside the input
// count or beside it:
//
//   OpenAI shape     prompt_tokens INCLUDES prompt_tokens_details.cached
//   Anthropic shape  input_tokens EXCLUDES cache_creation / cache_read
//
// Copying those stored fields onto an OpenAI-protocol response therefore
// answers the client in a foreign accounting. Pre-fix, this upstream's
// `input_tokens: 40` reached an OpenAI client verbatim while the total
// had folded all 140 input tokens in, so `/v1/chat/completions` reported
// `40 + 10 = 150` and dropped the cache detail entirely, and
// `/v1/responses` reported `cached_tokens: 70` against
// `input_tokens: 40` — a subset larger than its own superset.
//
// The rule this pins, on both exits of every cell:
//
//   client      → the caller's OWN protocol's accounting
//   UsageEvent  → the upstream's raw counters, untouched
//
// so a call bills identically whichever protocol addressed it, while no
// client is ever handed another protocol's numbers.
//
// The mirror direction (`/v1/messages` over an OpenAI upstream) is
// AIBP-Cloud#1405 and has its own spec —
// `messages-openai-cache-tokens-e2e.test.ts`.
//
// References:
// - https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
// - https://platform.openai.com/docs/api-reference/chat/object
// - https://platform.openai.com/docs/api-reference/responses/object

const CALLER_PLAINTEXT = "sk-usage-matrix-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "e2e";
const MOCK_AK_ID = "mock-ak-id";
const MOCK_AK_SECRET = "mock-ak-secret";
const SLS_PROJECT = "usage-matrix-proj";
const LOGSTORE = "usage-matrix-store";

// One call, as the Anthropic upstream reports it. The model read
// 40 + 30 + 70 = 140 input tokens and 150 in total; no client may be
// told otherwise, whichever protocol it asks in.
const UNCACHED_IN = 40;
const CACHE_WRITE = 30;
const CACHE_READ = 70;
const OUT = 10;
const TOTAL_IN = UNCACHED_IN + CACHE_WRITE + CACHE_READ;
const TOTAL = TOTAL_IN + OUT;

// The same call under OpenAI accounting, for the non-conversion cell:
// one prompt count that already contains the cache read.
const OAI_PROMPT = 120;
const OAI_CACHED = 70;
const OAI_OUT = 9;

const ANTHROPIC_MODEL = "usage-matrix-anthropic";
const ANTHROPIC_STREAM_MODEL = "usage-matrix-anthropic-stream";
const OPENAI_MODEL = "usage-matrix-openai";

const ANTHROPIC_BODY = {
  id: "msg_usage_matrix",
  type: "message",
  role: "assistant",
  model: "claude-3-5-haiku-20241022",
  content: [{ type: "text", text: "ok" }],
  stop_reason: "end_turn",
  usage: {
    input_tokens: UNCACHED_IN,
    output_tokens: OUT,
    cache_creation_input_tokens: CACHE_WRITE,
    cache_read_input_tokens: CACHE_READ,
  },
};

// Anthropic's real streaming split: `message_start` carries the input
// side (cache counters included), `message_delta` closes with the output.
const ANTHROPIC_STREAM_FRAMES = [
  `event: message_start\ndata: ${JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_usage_matrix",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: {
        input_tokens: UNCACHED_IN,
        cache_creation_input_tokens: CACHE_WRITE,
        cache_read_input_tokens: CACHE_READ,
        output_tokens: 1,
      },
    },
  })}\n\n`,
  `event: content_block_delta\ndata: ${JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "ok" },
  })}\n\n`,
  `event: message_delta\ndata: ${JSON.stringify({
