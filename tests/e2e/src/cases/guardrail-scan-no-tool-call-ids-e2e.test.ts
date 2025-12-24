import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// What a guardrail scans of a tool call: its name and arguments, never its
// id. An id is an opaque handle linking a call to its result — the caller's
// replayed ids on the way in, the upstream's freshly minted ones on the way
// out — so neither direction may hand one to a guardrail, on any surface,
// streamed or not. A moderation guardrail at both hook points records every
// text it is sent.

const CALLER = "sk-guardrail-scan-no-tool-call-ids";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

// Caller-replayed ids, one carrying a thought signature, and the ids the
// upstream mints. None may appear in any scanned text.
const IN_ID = "call_INIDMARK__thought__INSIGMARK";
const IN_ITEM_ID = "fc_INITEMMARK";
const OUT_CHAT_ID = "call_OUTIDCHAT";
const OUT_TOOLU_ID = "toolu_OUTIDMSGS";
const OUT_CALL_ID = "call_OUTIDRESP";
const OUT_ITEM_ID = "fc_OUTIDITEM";
const ID_MARKS = ["INIDMARK", "INSIGMARK", "INITEMMARK", "OUTID"];

const TOOL = "get_weather";
const IN_ARGS = JSON.stringify({ city: "INARGMARK" });
const OUT_ARGS = JSON.stringify({ city: "OUTARGMARK" });

const CHAT_TOOL = {
  type: "function",
  function: {
    name: TOOL,
    parameters: { type: "object", properties: { city: { type: "string" } } },
  },
};
const ANTHROPIC_TOOL = { name: TOOL, input_schema: CHAT_TOOL.function.parameters };
const RESPONSES_TOOL = { type: "function", name: TOOL, parameters: CHAT_TOOL.function.parameters };

const sse = (events: unknown[]) =>
  events.map((e) => (typeof e === "string" ? `data: ${e}\n\n` : `data: ${JSON.stringify(e)}\n\n`)).join("");

const anthropicSse = (events: Array<Record<string, unknown>>) =>
  events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join("");

function chatReply(stream: boolean): string {
  if (!stream) {
    return JSON.stringify({
      id: "chatcmpl-1",
      object: "chat.completion",
      created: 1,
      model: "gpt-4o",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: null,
            tool_calls: [{ id: OUT_CHAT_ID, type: "function", function: { name: TOOL, arguments: OUT_ARGS } }],
          },
          finish_reason: "tool_calls",
        },
      ],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    });
  }
  const chunk = (delta: Record<string, unknown>, finish_reason: string | null = null) => ({
    id: "chatcmpl-1",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-4o",
    choices: [{ index: 0, delta, finish_reason }],
  });
  return sse([
    chunk({ role: "assistant", content: null }),
    chunk({ tool_calls: [{ index: 0, id: OUT_CHAT_ID, type: "function", function: { name: TOOL, arguments: "" } }] }),
    chunk({ tool_calls: [{ index: 0, function: { arguments: OUT_ARGS } }] }),
    chunk({}, "tool_calls"),
    "[DONE]",
  ]);
}

function messagesReply(stream: boolean): string {
  if (!stream) {
    return JSON.stringify({
