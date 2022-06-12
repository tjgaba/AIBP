import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// An OpenAI-compatible transcription upstream may report its usage in
// chat's `prompt_tokens` / `completion_tokens` rather than the
// transcription object's `input_tokens` / `output_tokens`. Those tokens
// must be recorded on every audio route that reads a usage block.

const CALLER_PLAINTEXT = "sk-audio-chat-style-usage";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const PROMPT_TOKENS = 31;
const COMPLETION_TOKENS = 9;
const PROMPT_AUDIO_TOKENS = 25;
const COMPLETION_AUDIO_TOKENS = 4;
const USAGE = {
  prompt_tokens: PROMPT_TOKENS,
  completion_tokens: COMPLETION_TOKENS,
  total_tokens: PROMPT_TOKENS + COMPLETION_TOKENS,
  prompt_tokens_details: { audio_tokens: PROMPT_AUDIO_TOKENS },
  completion_tokens_details: { audio_tokens: COMPLETION_AUDIO_TOKENS },
};
const JSON_BODY = JSON.stringify({ text: "hello world", usage: USAGE });
const FRAME_END = "\r\n\r\n";
const SSE_BODY = [
  `data: ${JSON.stringify({ type: "transcript.text.delta", delta: "hello world" })}`,
  `data: ${JSON.stringify({ type: "transcript.text.done", text: "hello world", usage: USAGE })}`,
  "data: [DONE]",
]
  .join(FRAME_END)
  .concat(FRAME_END);

interface OtlpReceiver {
  url: string;
