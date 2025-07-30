import { createHash } from "node:crypto";
import { createServer, type ServerResponse, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a stream to a Claude-protocol upstream that stops before its closing
// `message_delta` — the client goes away, or the upstream fails mid-stream.
// Claude reports the input and cache counts on the first event,
// `message_start`, so the usage event must carry those as reported rather
// than an estimate of the prompt, as `/v1/messages` does. Covered for a chat
// completions stream (with and without `include_usage`) on Anthropic and on
// Claude on Vertex AI, and for a Responses API stream on Anthropic.

const CALLER = "sk-claude-stream-early-stop";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const LOGSTORE = "claude-early-stop-store";

const INPUT = 1699;
const CACHE_READ = 300;
const CACHE_WRITE = 40;

function startFrames(): string {
  return [
    {
      type: "message_start",
      message: {
        id: "msg_early_stop",
        type: "message",
        role: "assistant",
        content: [],
        model: "claude-haiku-4-5",
        stop_reason: null,
        stop_sequence: null,
        usage: {
          input_tokens: INPUT,
          cache_read_input_tokens: CACHE_READ,
          cache_creation_input_tokens: CACHE_WRITE,
          output_tokens: 1,
        },
      },
    },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "One, " } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "two, " } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "three." } },
  ]
    .map((f) => `event: ${f.type}\ndata: ${JSON.stringify(f)}\n\n`)
    .join("");
}

const UPSTREAM_ERROR = `event: error\ndata: ${JSON.stringify({
  type: "error",
  error: { type: "overloaded_error", message: "Overloaded" },
})}\n\n`;

const stalled: ServerResponse[] = [];

function startUpstream(): Server {
