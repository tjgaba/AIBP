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

// E2E: with `stream_options.include_usage`, the Claude and Gemini bridges keep
// the upstream's usage off every chunk and send it on one usage-only chunk at
// the end. A stream that stops before that end — an in-stream upstream error,
// or the client going away — must still account the latest usage the upstream
// reported, in the usage event, as it does without `include_usage`.
//
// Each mock model reports usage, then fails ("error") or stalls ("hang", the
// client then disconnects) before the stream ends.

const CALLER = "sk-chat-bridge-include-usage-abort";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const SLS_PROJECT = "include-usage-abort-proj";
const LOGSTORE = "include-usage-abort-store";

function anthropicFrames(): string {
  return [
    {
      type: "message_start",
      message: {
        id: "msg_abort",
        type: "message",
        role: "assistant",
        content: [],
        model: "claude-sonnet-4-5",
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 21, output_tokens: 1 },
      },
    },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Paris." } },
    { type: "content_block_stop", index: 0 },
    { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 5 } },
  ]
    .map((f) => `event: ${f.type}\ndata: ${JSON.stringify(f)}\n\n`)
    .join("");
}

const ANTHROPIC_ERROR = `event: error\ndata: ${JSON.stringify({
  type: "error",
  error: { type: "overloaded_error", message: "Overloaded" },
})}\n\n`;

// Gemini reports running counts on a frame before the last one.
const GEMINI_FIRST_FRAME = `data: ${JSON.stringify({
  candidates: [{ content: { role: "model", parts: [{ text: "Par" }] } }],
  usageMetadata: { promptTokenCount: 21, candidatesTokenCount: 2, totalTokenCount: 23 },
  modelVersion: "gemini-2.5-flash",
})}\r\n\r\n`;

const stalled: ServerResponse[] = [];

function startUpstream(): Server {
  return createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const path = req.url ?? "";
      const body = JSON.parse(raw || "{}") as Record<string, unknown>;
      const target = path.includes(":stream") ? path : String(body.model ?? "");
      res.writeHead(200, { "content-type": "text/event-stream" });
      if (target.includes("gemini")) {
        res.write(GEMINI_FIRST_FRAME);
        if (target.includes("cut-error")) {
          res.end("data: {not json\r\n\r\n");
        } else {
          stalled.push(res);
        }
        return;
      }
      res.write(anthropicFrames());
      if (target.includes("cut-error")) {
        res.end(ANTHROPIC_ERROR);
      } else {
        stalled.push(res);
      }
    });
  });
