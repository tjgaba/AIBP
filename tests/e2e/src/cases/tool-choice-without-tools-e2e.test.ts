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

// AIBP-Cloud#1614: a `tool_choice` that reaches an upstream without an
// accompanying `tools` list is rejected — OpenAI-compatible endpoints
// answer 400 "'tool_choice' is only allowed when 'tools' are specified",
// and Anthropic refuses the same pair. The Responses API accepts it, and
// the Codex CLI serialises its context-compaction call exactly that way
// (`"tools": []`, `"tool_choice": "auto"`, `"parallel_tool_calls": false`),
// so every compaction through a bridged model used to fail.
//
// Each protocol converter must therefore drop `tool_choice` whenever the
// tool list translates to nothing — an empty list, or one holding only
// tools the target protocol cannot express. The three directions pinned
// here are the three converters that emit the two fields:
//
//   1. Responses → chat completions
//   2. Anthropic Messages → chat completions
//   3. chat completions → Anthropic Messages

const CALLER_PLAINTEXT = "sk-tool-choice-1614";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const CHAT_REPLY = {
  id: "chatcmpl-1614",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "bridged-chat-model",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "compacted" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 8, completion_tokens: 4, total_tokens: 12 },
};
