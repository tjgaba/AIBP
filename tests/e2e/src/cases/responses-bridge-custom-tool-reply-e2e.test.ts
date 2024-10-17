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
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for the REPLY direction of the `/v1/responses` → chat-completions
// bridge, plus the buffered `/v1/chat/completions` usage block.
//
// Two contracts.
//
// 1. A caller that registered a `custom` (freeform) tool gets the model's
//    call back as a `custom_tool_call` item carrying the freeform `input`.
//    The request side reaches a chat upstream by offering that tool as a
//    function taking one string, so the reply arrives as an ordinary chat
//    tool call — and used to be handed back as a `function_call` item whose
//    `arguments` were the gateway's own single-string wrapper. A client
//    written against the Responses API then never matched the call to the
//    tool it had registered. Streaming carries the same item, with the
//    `response.custom_tool_call_input.*` events rather than the
//    `response.function_call_arguments.*` ones.
//
// 2. On a buffered `/v1/chat/completions` whose upstream reports no `usage`,
//    the client-visible usage block is the same local estimate the usage
//    record gets. It used to be left at the upstream's zeros while the
//    dashboard billed the estimate, so a caller had no way to reconcile the
//    two.
//
// The chat bridge is reached by declaring an EMPTY `apis` map on the
// provider key — the operator saying "this OpenAI-compatible endpoint has
// no `/v1/responses`".

const CALLER_PLAINTEXT = "sk-responses-bridge-custom-tool-reply";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

const CREDENTIAL_REF = "e2e";
const MOCK_AK_ID = "mock-ak-id";
const MOCK_AK_SECRET = "mock-ak-secret";
const SLS_PROJECT = "custom-tool-reply-proj";
const LOGSTORE = "custom-tool-reply-store";

const PATCH_INPUT = '*** Begin Patch\n@@ a.txt\n-old\n+new\n*** End Patch';

/** The chat tool call an upstream makes against the translated tool. */
const TOOL_CALL = {
  id: "call_ct1",
  type: "function",
  function: {
    name: "apply_patch",
    arguments: JSON.stringify({ content: PATCH_INPUT }),
  },
};

const CHAT_TOOL_CALL_REPLY = {
  id: "chatcmpl-custom-tool",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "relay-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: null, tool_calls: [TOOL_CALL] },
      finish_reason: "tool_calls",
    },
  ],
  usage: { prompt_tokens: 12, completion_tokens: 8, total_tokens: 20 },
};

/** The same call, streamed: id + name first, arguments in two fragments. */
const CHAT_TOOL_CALL_STREAM_EVENTS = [
  JSON.stringify({
    id: "chatcmpl-custom-tool-stream",
    object: "chat.completion.chunk",
    model: "relay-mini",
    choices: [
      {
        index: 0,
        delta: {
          role: "assistant",
          tool_calls: [
            {
              index: 0,
              id: "call_ct1",
              type: "function",
              function: { name: "apply_patch", arguments: "" },
            },
          ],
        },
        finish_reason: null,
      },
    ],
  }),
  JSON.stringify({
    id: "chatcmpl-custom-tool-stream",
    object: "chat.completion.chunk",
    model: "relay-mini",
    choices: [
      {
        index: 0,
        delta: {
          tool_calls: [
            {
              index: 0,
              function: {
                arguments: JSON.stringify({ content: PATCH_INPUT }).slice(0, 20),
              },
            },
          ],
        },
        finish_reason: null,
      },
    ],
  }),
  JSON.stringify({
    id: "chatcmpl-custom-tool-stream",
    object: "chat.completion.chunk",
    model: "relay-mini",
    choices: [
