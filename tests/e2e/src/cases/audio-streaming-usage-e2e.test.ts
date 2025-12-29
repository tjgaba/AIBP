import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E regression for AIBP-Cloud#1138: a `stream=true` transcription must
// be billed for the tokens the upstream reports.
//
// The transcribe models answer a streaming transcription with
// `text/event-stream`: `transcript.text.delta` events and a terminal
// `transcript.text.done` carrying the same `usage` block the
// non-streaming response would have returned. Pre-fix the audio handler
// only looked for a JSON object, so the whole streaming surface emitted
// zero tokens — unbilled spend that also never moved TPM/TPD, while the
// identical non-streaming request billed normally.
//
// Usage telemetry has no cp-api receiver in DP e2e, so — like the
// /v1/responses streaming test (#808) — the emitted values are observed
// through the per-env OTLP/HTTP fan-out.

const CALLER_PLAINTEXT = "sk-issue-1138-audio-stream";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const INPUT_TOKENS = 26;
const OUTPUT_TOKENS = 12;

// Real streaming-transcription wire shape.
// CRLF, not LF: that is how OpenAI frames this stream, and a decoder
// that only knows `\n\n` unlocks no event at all on it — which is how a
// streamed transcription came to bill zero tokens against the real
// provider while this spec passed against an LF mock (#998 follow-up).
const FRAME_END = "\r\n\r\n";
const TRANSCRIPT_SSE = [
  `data: ${JSON.stringify({ type: "transcript.text.delta", delta: "hello" })}`,
  `data: ${JSON.stringify({ type: "transcript.text.delta", delta: " world" })}`,
  `data: ${JSON.stringify({
    type: "transcript.text.done",
    text: "hello world",
    usage: {
      type: "tokens",
      input_tokens: INPUT_TOKENS,
      output_tokens: OUTPUT_TOKENS,
