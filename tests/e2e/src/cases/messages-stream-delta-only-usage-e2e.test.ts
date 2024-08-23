import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: AIBP-Cloud#952 — streaming /v1/messages against a relay backend
// that ships NO usage block on message_start (id/model present) and
// reports cumulative input/cache counts only on the terminal
// message_delta. Pre-fix the DP emitted prompt_tokens=0 for these
// streams (cp-api stored NULL, the dashboard displayed 0 and the
// request billed as zero input).
//
// Mirrors the wire shape observed in the POC: message_start carries a
// `gen_*` id and the model but no usage; the final message_delta
// carries the full cumulative usage.

const CALLER_PLAINTEXT = "sk-anth-952-delta-usage-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const INPUT_TOKENS = 11504;
const OUTPUT_TOKENS = 136;
const STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "gen_01E2E952",
      role: "assistant",
      content: [],
      model: "mco-5",
      stop_reason: null,
      // no usage block — the #952 relay-backend shape
    },
  }),
  JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "hello there" },
  }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({
    type: "message_delta",
    delta: { stop_reason: "end_turn" },
    usage: { input_tokens: INPUT_TOKENS, output_tokens: OUTPUT_TOKENS },
  }),
  JSON.stringify({ type: "message_stop" }),
];

describe("anthropic /v1/messages stream with usage only on message_delta (#952)", () => {
  let app: SpawnedApp | undefined;
