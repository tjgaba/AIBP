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

// E2E: a chat completion carries the upstream's audio-token breakdown.
//
// An audio-capable chat model reports `prompt_tokens_details.audio_tokens`
// and `completion_tokens_details.audio_tokens` beside the cache and reasoning
// counters. The gateway kept them for its usage record but rendered the
// caller's `usage` without them, so a client pricing audio separately saw a
// response with no audio in it. They are passed on exactly when the upstream
// reported them, under OpenAI's own names — on the non-streamed body and on
// the stream's final usage chunk — and never invented for an upstream that
// did not report them.

const CALLER = "sk-chat-usage-audio-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const AUDIO_USAGE = {
  prompt_tokens: 120,
  completion_tokens: 80,
  total_tokens: 200,
  prompt_tokens_details: { cached_tokens: 0, audio_tokens: 100 },
  completion_tokens_details: { reasoning_tokens: 0, audio_tokens: 64 },
};
const PLAIN_USAGE = { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10 };
/** What OpenAI sends for a text-only request: every counter, all zero. */
const ZERO_USAGE = {
  prompt_tokens: 7,
  completion_tokens: 3,
  total_tokens: 10,
  prompt_tokens_details: { cached_tokens: 0, audio_tokens: 0 },
  completion_tokens_details: {
    reasoning_tokens: 0,
    audio_tokens: 0,
    accepted_prediction_tokens: 0,
    rejected_prediction_tokens: 0,
  },
};
type Kind = "audio" | "plain" | "zero";
const modelName = (kind: Kind, stream: boolean) => `usage-${kind}${stream ? "-stream" : ""}`;

/** The mock streams whenever it has stream events, so each mode gets its own. */
function upstreamReporting(usage: Record<string, unknown>, stream: boolean) {
  if (!stream) {
    return startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-audio",
        object: "chat.completion",
        model: "gpt-4o-audio-preview",
        choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
