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

// E2E for AIBP-Cloud#936: OpenAI's reasoning models (o-series, gpt-5 and
// later) reject `max_tokens` on Chat Completions and take the cap as
// `max_completion_tokens`. A caller that sends the long-standing
// `max_tokens` to one of them through an `openai` or `azure-openai` key
// must reach the upstream with `max_completion_tokens` instead — from every
// inbound protocol that ends in an upstream Chat Completions call — while
// every other parameter, and every non-reasoning model, is forwarded as
// sent. An operator's own `param_renames` on the key still decides last.

const CALLER_PLAINTEXT = "sk-reasoning-token-cap-936";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const auth = { authorization: `Bearer ${CALLER_PLAINTEXT}` };

const CHAT_BODY = {
  id: "chatcmpl-936",
  object: "chat.completion",
  created: 1,
  model: "upstream",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};
const CHAT_STREAM = [
  JSON.stringify({
    id: "chatcmpl-936",
    object: "chat.completion.chunk",
    model: "upstream",
    choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  }),
  "[DONE]",
];

type Key =
  | "openai"
  | "openai-stream"
  | "openai-bridged-responses"
  | "openai-operator-rename"
  | "openai-default-cap"
  | "azure"
  | "azure-default-cap"
  | "openrouter";
type Inbound = "chat" | "chat-stream" | "messages" | "responses";

interface Case {
  label: string;
  key: Key;
  inbound: Inbound;
