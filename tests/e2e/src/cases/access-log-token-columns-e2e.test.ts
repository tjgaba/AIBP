import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the access-log line of a request whose upstream reported usage
// carries the token counts, on every endpoint — not only on
// /v1/chat/completions. A non-streamed /v1/messages or /v1/embeddings line
// used to have no token fields at all while the same request's usage event
// carried the counts, so an operator reading the log saw a billed request as
// a token-less one.
//
// It also pins the line's field names: the ones that report the same figure
// as the usage event are written under the event's names (`status_code`,
// `error_class`, `requested_model`, `downstream_latency_ms`), and the old
// names are gone rather than written beside them.

const CALLER_PLAINTEXT = "sk-access-log-token-columns";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CHAT_BODY = {
  id: "chatcmpl-tok",
  object: "chat.completion",
  created: 1,
  model: "tok-upstream",
  choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10 },
};

const RESPONSES_BODY = {
  id: "resp_tok",
  object: "response",
  model: "tok-upstream",
  status: "completed",
  output: [
    {
      type: "message",
      id: "msg_tok",
      role: "assistant",
      content: [{ type: "output_text", text: "hi" }],
    },
  ],
  usage: { input_tokens: 6, output_tokens: 2, total_tokens: 8 },
};

// One body the single-shot endpoints' parsers all accept: 3 tokens in, 2 out.
const SINGLE_SHOT_BODY = {
  id: "cmpl-tok",
  object: "text_completion",
  created: 1,
  model: "tok-upstream",
  text: "hi",
  choices: [{ index: 0, text: "hi", finish_reason: "stop" }],
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2], url: "https://example.com/i.png" }],
  results: [{ index: 0, relevance_score: 0.9 }],
  usage: {
    prompt_tokens: 3,
    completion_tokens: 2,
    total_tokens: 5,
    input_tokens: 3,
    output_tokens: 2,
  },
};

/** One `key=value` field of an access-log line. */
function field(line: string, name: string): string | undefined {
  const m = line.match(new RegExp(`\\b${name}=(?:"([^"]*)"|([^\\s]+))`));
  if (!m) return undefined;
  return m[1] ?? m[2];
}
