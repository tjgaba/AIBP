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

// E2E: a chat completion relays the upstream's usage breakdown as reported.
//
// An OpenAI upstream reports every `*_tokens_details` counter it knows,
// zeros included — a prompt-cache hit beside `audio_tokens: 0`, a
// Predicted Outputs count beside `rejected_prediction_tokens: 0`. The caller
// gets each counter the upstream reported, with its value, and none it did
// not. A stream's `include_usage` frame carries the usage with an empty
// `choices` array, as the upstream sends it.

const CALLER = "sk-chat-usage-details-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const REPORTED_USAGE = {
  prompt_tokens: 1300,
  completion_tokens: 50,
  total_tokens: 1350,
  prompt_tokens_details: { cached_tokens: 1024, audio_tokens: 0, text_tokens: 1200, image_tokens: 100 },
  completion_tokens_details: {
    reasoning_tokens: 0,
    audio_tokens: 0,
    text_tokens: 50,
    accepted_prediction_tokens: 12,
    rejected_prediction_tokens: 0,
  },
};
const BARE_USAGE = { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10 };
type Kind = "reported" | "bare";
const modelName = (kind: Kind, stream: boolean) => `details-${kind}${stream ? "-stream" : ""}`;

const completion = (usage: Record<string, unknown>) => ({
  id: "chatcmpl-details",
  object: "chat.completion",
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
  usage,
});

/** The mock streams whenever it has stream events, so each mode gets its own. */
function upstreamReporting(usage: Record<string, unknown>, stream: boolean) {
  if (!stream) return startOpenAiUpstream({ nonStreamBody: completion(usage) });
  const chunk = (body: Record<string, unknown>) =>
    JSON.stringify({ id: "chatcmpl-details", object: "chat.completion.chunk", model: "gpt-4o-mini", ...body });
  return startOpenAiUpstream({
    nonStreamBody: completion(usage),
    streamEvents: [
      chunk({ choices: [{ index: 0, delta: { role: "assistant", content: "hi" }, finish_reason: null }] }),
      chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
      chunk({ choices: [], usage }),
      "[DONE]",
    ],
  });
}
