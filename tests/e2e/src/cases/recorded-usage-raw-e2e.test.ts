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
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// The usage record carries the upstream's counters exactly as reported;
// only what a CLIENT is told is adapted to the client's protocol.
//
// Gemini reports thinking tokens (`thoughtsTokenCount`) in a counter of
// their own, and on some model versions BESIDE `candidatesTokenCount`
// rather than inside it — `totalTokenCount` says which. OpenAI accounting
// has no third output bucket, so an OpenAI- or Anthropic-shape answer
// folds the thoughts into its completion count. The record must not: it
// keeps `candidatesTokenCount` as the completion, `thoughtsTokenCount` as
// the reasoning and `totalTokenCount` as the total, and the control plane
// reads that identity itself.
//
// The record's `total_tokens` is the upstream's own total and nothing
// else: an upstream that reports none records none, because a sum
// computed here that happens to equal prompt + completion + reasoning
// would read as reasoning counted beside the completion.
//
// Every inbound protocol records the same row for the same upstream
// call, `/v1/messages` and `/v1/completions` included.
//
// References:
// - https://ai.google.dev/api/generate-content#UsageMetadata
// - https://platform.openai.com/docs/api-reference/chat/object
// - https://platform.openai.com/docs/api-reference/completions/object

const CALLER_PLAINTEXT = "sk-recorded-usage-raw";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "e2e";
const LOGSTORE = "recorded-usage-store";

// One Gemini thinking call whose candidates EXCLUDE the thoughts:
// 100 + 20 + 30 == 150.
const PROMPT = 100;
const CANDIDATES = 20;
const THOUGHTS = 30;
const TOTAL = PROMPT + CANDIDATES + THOUGHTS;

const GEMINI_MODEL = "raw-usage-gemini";
const GEMINI_STREAM_MODEL = "raw-usage-gemini-stream";
const OPENAI_MODEL = "raw-usage-openai";
const OPENAI_NO_TOTAL_MODEL = "raw-usage-openai-no-total";
const GEMINI_NO_TOTAL_MODEL = "raw-usage-gemini-no-total";
const ALL_MODELS = [
  GEMINI_MODEL,
  GEMINI_STREAM_MODEL,
  OPENAI_MODEL,
  OPENAI_NO_TOTAL_MODEL,
  GEMINI_NO_TOTAL_MODEL,
];

const GEMINI_BODY = {
  candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
  usageMetadata: {
    promptTokenCount: PROMPT,
    candidatesTokenCount: CANDIDATES,
    thoughtsTokenCount: THOUGHTS,
    totalTokenCount: TOTAL,
  },
  modelVersion: "gemini-2.5-flash",
};

// The same call from an upstream that omits `totalTokenCount`: nothing
// says the thoughts sit beside the candidates.
const GEMINI_NO_TOTAL_BODY = {
  ...GEMINI_BODY,
  usageMetadata: {
    promptTokenCount: PROMPT,
    candidatesTokenCount: CANDIDATES,
    thoughtsTokenCount: THOUGHTS,
  },
};

// Vertex stamps `usageMetadata` on every streamed frame. A frame may hold
// `trafficType` alone (the captured gemini-2.5-flash shape: only the last
// frame has counts) or cumulative counts; the stream must record the same
// raw row either way.
const GEMINI_STREAM_FRAMES = [
  `data: ${JSON.stringify({
    candidates: [{ content: { role: "model", parts: [{ text: "o" }] } }],
    usageMetadata: { trafficType: "ON_DEMAND" },
  })}\n\n`,
  `data: ${JSON.stringify({
    candidates: [{ content: { role: "model", parts: [{ text: "k" }] } }],
    usageMetadata: {
      promptTokenCount: PROMPT,
      candidatesTokenCount: 5,
      thoughtsTokenCount: THOUGHTS,
      totalTokenCount: PROMPT + 5 + THOUGHTS,
      trafficType: "ON_DEMAND",
    },
  })}\n\n`,
  `data: ${JSON.stringify({
    candidates: [{ content: { role: "model", parts: [{ text: "!" }] }, finishReason: "STOP" }],
    usageMetadata: {
      promptTokenCount: PROMPT,
      candidatesTokenCount: CANDIDATES,
      thoughtsTokenCount: THOUGHTS,
      totalTokenCount: TOTAL,
      trafficType: "ON_DEMAND",
    },
  })}\n\n`,
];

// An OpenAI-compatible reasoning answer: reasoning INSIDE the completion.
const OAI_PROMPT = 40;
const OAI_COMPLETION = 25;
const OAI_REASONING = 10;
const OAI_TOTAL = OAI_PROMPT + OAI_COMPLETION;

function openAiChatBody(withTotal: boolean): unknown {
  return {
    id: "chatcmpl-raw-usage",
    object: "chat.completion",
    created: 1_700_000_000,
    model: "gpt-5-mini",
    choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
    usage: {
      prompt_tokens: OAI_PROMPT,
      completion_tokens: OAI_COMPLETION,
      ...(withTotal ? { total_tokens: OAI_TOTAL } : {}),
      completion_tokens_details: { reasoning_tokens: OAI_REASONING },
    },
  };
}

const OPENAI_COMPLETIONS_BODY = {
  id: "cmpl-raw-usage",
  object: "text_completion",
  created: 1_700_000_000,
  model: "gpt-5-mini",
  choices: [{ index: 0, text: "ok", finish_reason: "stop" }],
  usage: {
    prompt_tokens: OAI_PROMPT,
    completion_tokens: OAI_COMPLETION,
    total_tokens: OAI_TOTAL,
    completion_tokens_details: { reasoning_tokens: OAI_REASONING },
  },
};

interface Called {
  status: number;
  requestId: string;
  text: string;
}

/** A `key=value` field of a log line. */
function field(line: string, name: string): string | undefined {
  const m = line.match(new RegExp(`\\b${name}=(?:"([^"]*)"|([^\\s]+))`));
  if (!m) return undefined;
