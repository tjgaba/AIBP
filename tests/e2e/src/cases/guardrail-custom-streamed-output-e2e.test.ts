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

// E2E: a `kind: custom` OUTPUT guardrail on a STREAMED response, on every
// streamed LLM route. The script is the operator's policy over the generated
// content, so on each route it must:
//   - see that content (a phrase the script blocks on is actually blocked);
//   - decide before any of it reaches the caller (the refused content, and
//     the clean text streamed ahead of it, never appear on the wire);
//   - when it faults on a fail-closed row, refuse before any content goes
//     out rather than after.
// A clean stream still reaches the caller whole, and a monitor-mode row —
// which never holds a stream back — still judges what was streamed, so its
// would-be block reaches the usage event.
//
// The row uses the kind's default streaming mode, so nothing here depends on
// the operator having picked `buffer_full`.

const CALLER = "sk-custom-streamed-output-e2e";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "custom-streamed-output-events";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const LEAD = "Sure, here is the plan you asked for. ";
const MARKER = "cstmstreamedmarker";
const CLEAN_TAIL = "Nothing else to add.";

const SCRIPT_BLOCK = `
export function checkOutput(ctx) {
  return ctx.text.includes("${MARKER}") ? { action: "block" } : { action: "none" };
}`;
// An action the gateway does not know: a script fault.
const SCRIPT_FAULT = `export function checkOutput() { return { action: "permit" }; }`;

// The same generated text in each wire protocol: the lead, then the marker
// split across two deltas (or, for the clean stream, a clean tail).
const pieces = (risky: boolean) => (risky ? [LEAD, "cstmstreamed", "marker"] : [LEAD, CLEAN_TAIL]);

const anthropicEvents = (risky: boolean) => [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_custom_stream",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  }),
  ...pieces(risky).map((text) =>
    JSON.stringify({
      type: "content_block_delta",
      index: 0,
      delta: { type: "text_delta", text },
    }),
  ),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({
    type: "message_delta",
    delta: { stop_reason: "end_turn" },
    usage: { output_tokens: 12 },
  }),
  JSON.stringify({ type: "message_stop" }),
];

const chatEvents = (risky: boolean) => [
  JSON.stringify({
    id: "chatcmpl-custom-stream",
