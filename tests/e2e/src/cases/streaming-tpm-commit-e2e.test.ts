import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for #688: streamed /v1/messages and /v1/responses skipped post-stream
// token accounting — their reservation dropped at handler return without ever
// committing the terminal token cost, so the TPM/TPD counters never moved and a
// caller could bypass token-rate limits (and hold more than N concurrent
// streams) simply by streaming. The fix carries the reservation into the
// end-of-stream guard and commits the terminal usage via
// `add_tokens_post_stream`, matching the chat streaming path.
//
// Both endpoints use a TPM cap of 10 against an upstream that reports 16 tokens
// per stream: the first streamed call must succeed (committing 16) and the next
// call must be rejected 429. Pre-fix the counter stayed 0 and the next call
// also succeeded. Covers the two dispatch families — /v1/messages via the
// cross-provider bridge and /v1/responses via the verbatim passthrough.

const TPM = 10;
const PROMPT_TOKENS = 8;
const COMPLETION_TOKENS = 8; // 8 + 8 = 16 > TPM → one stream exhausts it

const MSG_CALLER = "sk-688-msg-caller";
const RESP_CALLER = "sk-688-resp-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

// /v1/messages cross-provider: the request is bridged to the OpenAI-protocol
// upstream, so the mock speaks chat.completion.chunk with a trailing usage
// frame (OpenAI's real include_usage shape).
function chunk(json: Record<string, unknown>): string {
  return JSON.stringify({
    id: "chatcmpl-688",
    object: "chat.completion.chunk",
    created: 0,
    model: "up-688",
    ...json,
  });
}
const MSG_STREAM = [
  chunk({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: { content: "hi from 688" }, finish_reason: null }] }),
  chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
  chunk({
    choices: [],
    usage: {
      prompt_tokens: PROMPT_TOKENS,
      completion_tokens: COMPLETION_TOKENS,
      total_tokens: PROMPT_TOKENS + COMPLETION_TOKENS,
    },
