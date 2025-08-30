import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: parallel tool calls streamed by a Google AI Studio
// (`provider: "google"`) Model through Gemini's OpenAI-compatible
// `/chat/completions`.
//
// Gemini sends each call whole in its own chunk and gives the tool-call
// delta no `index` (chunks below are the shape captured from a live
// `gemini-3.6-flash` call; `extra_content` dropped). Every downstream
// surface groups streamed tool-call fragments by `index`, so both calls
// must come out as separate calls rather than one call whose arguments are
// `{"city":"Paris"}{"city":"Rome"}`.

const CALLER_PLAINTEXT = "sk-gemini-compat-parallel-tools-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const MODEL = "gemini-compat-parallel-tools";

function chunk(delta: Record<string, unknown>, finishReason?: string): string {
  return JSON.stringify({
    choices: [
      {
        delta: { role: "assistant", ...delta },
        index: 0,
        ...(finishReason ? { finish_reason: finishReason } : {}),
      },
    ],
    created: 1791799167,
    id: "fq_MarinFa2u_PUPtb3C4A0",
    model: "gemini-3.6-flash",
    object: "chat.completion.chunk",
  });
}

function toolCall(id: string, city: string) {
  return {
