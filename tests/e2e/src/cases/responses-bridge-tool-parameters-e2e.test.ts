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

// E2E for the tool half of the `/v1/responses` → chat-completions bridge,
// and for its counterpart on the chat → Anthropic converter.
//
// Three contracts are pinned here.
//
// 1. Every tool parameter a Responses caller sets reaches the upstream in a
//    shape a plain OpenAI-compatible endpoint accepts: a `custom` (freeform)
//    tool as a function tool, `parallel_tool_calls` verbatim, and an
//    `allowed_tools` choice narrowed to its bare mode. All three used to be
//    dropped, so a caller that asked for a forced call to one of two tools
//    got an unconstrained answer instead.
//
// 2. A tool result that is a JSON object reaches the upstream as that JSON
//    serialised. The chat `tool` role carries a string, and the bridge used
//    to render anything that was not a string as an empty one — the model
//    saw a tool that had returned nothing.
//
// 3. `parallel_tool_calls` survives the chat → Anthropic converter, which
//    has no top-level field of that name: it becomes
//    `tool_choice.disable_parallel_tool_use`. Flattened onto the body as it
//    was, Anthropic rejects it as an unknown parameter.
//
// The chat bridge is reached by declaring an EMPTY `apis` map on the
// provider key — the operator saying "this OpenAI-compatible endpoint has
// no `/v1/responses`".

const CALLER_PLAINTEXT = "sk-responses-bridge-tool-parameters";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

const CHAT_REPLY = {
  id: "chatcmpl-tool-parameters",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "relay-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "done" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 12, completion_tokens: 3, total_tokens: 15 },
