import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  invokeChunk,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// Prompt caching for Claude behind the two platform adapters: Amazon
// Bedrock (InvokeModel when not streaming, ConverseStream when a chat
// completions request streams, InvokeModelWithResponseStream when a
// `/v1/messages` one does) and Vertex AI (rawPredict).
//
// A caller's `cache_control` markers reach the upstream where the caller
// put them — as `cache_control` on the Anthropic body InvokeModel and
// Vertex take, and as a Converse `cachePoint` block right after the marked
// system part, content part, tool result or tool definition. A model's
// `auto_prompt_caching` injects them into a chat completions or responses
// request that carries none. The cache counters the upstream returns come
// back to the caller and land on the usage event.
//
// Reference:
//   - <https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html>
//   - <https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching>
//   - <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/prompt-caching>

const CALLER_PLAINTEXT = "sk-claude-platform-prompt-caching";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "e2e";
const SLS_PROJECT = "claude-cache-proj";
const LOGSTORE = "claude-cache-store";

const BEDROCK_CLAUDE = "pc-bedrock-claude";
const BEDROCK_CLAUDE_AUTO = "pc-bedrock-claude-auto";
const BEDROCK_OPENAI = "pc-bedrock-openai";
const VERTEX_CLAUDE = "pc-vertex-claude";
const VERTEX_CLAUDE_AUTO = "pc-vertex-claude-auto";
const OPENAI = "pc-openai";
const ANTHROPIC = "pc-anthropic";
const MODELS = [
  ANTHROPIC,
  BEDROCK_CLAUDE,
  BEDROCK_CLAUDE_AUTO,
  BEDROCK_OPENAI,
  VERTEX_CLAUDE,
  VERTEX_CLAUDE_AUTO,
  OPENAI,
];

const UNCACHED_IN = 8;
const CACHE_READ = 3144;
const CACHE_WRITE = 100;
const OUT = 2;

const ANTHROPIC_REPLY = {
  id: "msg_cache",
  type: "message",
  role: "assistant",
  model: "claude",
  content: [{ type: "text", text: "ok" }],
  stop_reason: "end_turn",
  usage: {
    input_tokens: UNCACHED_IN,
    output_tokens: OUT,
    cache_read_input_tokens: CACHE_READ,
    cache_creation_input_tokens: CACHE_WRITE,
  },
};
const CONVERSE_REPLY = {
  output: { message: { role: "assistant", content: [{ text: "ok" }] } },
  stopReason: "end_turn",
  usage: { inputTokens: UNCACHED_IN, outputTokens: OUT, totalTokens: UNCACHED_IN + OUT },
  metrics: { latencyMs: 1 },
};
const OPENAI_REPLY = {
  id: "chatcmpl-cache",
  object: "chat.completion",
  created: 0,
  model: "gpt-4o",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: UNCACHED_IN, completion_tokens: OUT, total_tokens: UNCACHED_IN + OUT },
};
const CONVERSE_STREAM = eventStream([
  ["messageStart", { role: "assistant" }],
  ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "ok" } }],
  ["contentBlockStop", { contentBlockIndex: 0 }],
  ["messageStop", { stopReason: "end_turn" }],
  [
    "metadata",
    {
      usage: {
        inputTokens: UNCACHED_IN,
        outputTokens: OUT,
        totalTokens: UNCACHED_IN + OUT + CACHE_READ + CACHE_WRITE,
        cacheReadInputTokens: CACHE_READ,
        cacheWriteInputTokens: CACHE_WRITE,
      },
      metrics: { latencyMs: 1 },
    },
  ],
]);

const INVOKE_STREAM = Buffer.concat(
  [
    {
      type: "message_start",
      message: {
        id: "msg_cache_stream",
        type: "message",
        role: "assistant",
        model: "claude",
        content: [],
        usage: {
          input_tokens: UNCACHED_IN,
          output_tokens: 1,
          cache_read_input_tokens: CACHE_READ,
          cache_creation_input_tokens: CACHE_WRITE,
        },
      },
    },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "ok" } },
    { type: "content_block_stop", index: 0 },
    { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: OUT } },
    { type: "message_stop" },
  ].map(invokeChunk),
);

interface RecordingUpstream {
  baseUrl: string;
  received: Array<{ path: string; body: string }>;
  close(): Promise<void>;
}

/** Answers every platform route the gateway calls here, in its shape. */
async function startUpstream(): Promise<RecordingUpstream> {
  const received: Array<{ path: string; body: string }> = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "/").split("?")[0];
      received.push({ path, body: Buffer.concat(chunks).toString("utf8") });
      if (path.endsWith("/invoke-with-response-stream")) {
        res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
        res.end(INVOKE_STREAM);
        return;
      }
      if (path.endsWith("/converse-stream")) {
        res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
        res.end(CONVERSE_STREAM);
        return;
      }
      const reply = path.endsWith("/converse")
        ? CONVERSE_REPLY
        : path.endsWith("/chat/completions")
          ? OPENAI_REPLY
          : ANTHROPIC_REPLY;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify(reply));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () =>
      new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

const EPHEMERAL = { type: "ephemeral" };
const HOUR = { type: "ephemeral", ttl: "1h" };
const PNG_B64 = "iVBORw0KGgo=";

