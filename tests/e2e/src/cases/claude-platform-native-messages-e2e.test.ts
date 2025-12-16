import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  eventStreamException,
  invokeChunk,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// `/v1/messages` and `/v1/messages/count_tokens` for Claude on Amazon
// Bedrock and on Vertex AI go to the platform's own Anthropic Messages
// routes — InvokeModel / InvokeModelWithResponseStream / CountTokens on
// Bedrock, rawPredict / streamRawPredict / the count-tokens model on
// Vertex AI — with the caller's body, and the answer comes back in the
// Anthropic wire it arrived in. What an agent client depends on survives
// the round trip: thinking blocks and their signatures in both directions,
// images inside tool results, the cache counters on `message_start`, the
// upstream's own message id, stop reasons, and Anthropic error types for a
// failure inside the stream.
//
// On the way the body is adapted to what each platform accepts and nothing
// more: the model leaves the body for the URL, the platform's
// `anthropic_version` goes in, only the top-level fields the platform
// takes are kept, `metadata` carries `user_id` only, the `anthropic-beta`
// values the platform knows are sent (in the body on Bedrock, as the header
// on Vertex AI), and media named by URL is downloaded, since neither
// platform reads URLs.
//
// Reference:
//   - <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-request-response.html>
//   - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModelWithResponseStream.html>
//   - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_CountTokens.html>
//   - <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude>
//   - <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/count-tokens>
//   - <https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking>

const CALLER = "sk-claude-platform-native-messages";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const SLS_PROJECT = "claude-native-proj";
const LOGSTORE = "claude-native-store";

const BEDROCK = "nm-bedrock-claude";
const BEDROCK_THROTTLED = "nm-bedrock-throttled";
const BEDROCK_GUARDED = "nm-bedrock-guarded";
const VERTEX = "nm-vertex-claude";
const BEDROCK_NO_COUNT = "nm-bedrock-no-count";
const ANTHROPIC = "nm-anthropic";
const COUNT_GROUP = "nm-count-group";
const NO_COUNT_ID = "us.anthropic.claude-nocount-4-5-v1:0";
const BEDROCK_MANTLE_ONLY = "nm-bedrock-mantle-only";
const MANTLE_ONLY_ID = "global.anthropic.claude-opus-5-5";
const BEDROCK_OPERATOR_BETAS = "nm-bedrock-operator-betas";
const BEDROCK_FORWARDED_BETAS = "nm-bedrock-forwarded-betas";
const VERTEX_OPERATOR_BETAS = "nm-vertex-operator-betas";
const VERTEX_FORWARDED_BETAS = "nm-vertex-forwarded-betas";
// One beta Bedrock runs, one it refuses.
const OPERATOR_BETAS = "context-1m-2025-08-07,files-api-2025-04-14";
const BEDROCK_ID = "global.anthropic.claude-sonnet-4-5-20250929-v1:0";
const THROTTLED_ID = "us.anthropic.claude-throttle-4-5-v1:0";
const GUARDED_ID = "us.anthropic.claude-guarded-4-5-v1:0";
const VERTEX_ID = "claude-sonnet-4-5@20250929";
const FORBIDDEN = "PLATFORM-FORBIDDEN-WORD";

const PNG_B64 = "iVBORw0KGgo=";
const UNCACHED_IN = 8;
const CACHE_READ = 3144;
const CACHE_WRITE = 100;

function reply(id: string): Record<string, unknown> {
  return {
    id,
    type: "message",
    role: "assistant",
    model: "claude-sonnet-4-5-20250929",
    content: [
      { type: "thinking", thinking: "Let me look.", signature: "sig-reply" },
      { type: "redacted_thinking", data: "opaque-redacted" },
      { type: "text", text: "ok" },
    ],
    stop_reason: "pause_turn",
    stop_sequence: null,
    usage: {
      input_tokens: UNCACHED_IN,
      output_tokens: 2,
      cache_read_input_tokens: CACHE_READ,
      cache_creation_input_tokens: CACHE_WRITE,
      cache_creation: { ephemeral_5m_input_tokens: 40, ephemeral_1h_input_tokens: 60 },
    },
  };
}

function streamEvents(id: string, text: string): Array<Record<string, unknown>> {
  return [
    {
      type: "message_start",
      message: {
        id,
        type: "message",
        role: "assistant",
        model: "claude-sonnet-4-5-20250929",
        content: [],
        stop_reason: null,
        usage: {
          input_tokens: UNCACHED_IN,
          output_tokens: 1,
          cache_read_input_tokens: CACHE_READ,
          cache_creation_input_tokens: CACHE_WRITE,
          cache_creation: { ephemeral_5m_input_tokens: 40, ephemeral_1h_input_tokens: 60 },
        },
      },
    },
    { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "", signature: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "Let me look." } },
    { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "sig-stream" } },
    { type: "content_block_stop", index: 0 },
    { type: "content_block_start", index: 1, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 1, delta: { type: "text_delta", text } },
    { type: "content_block_stop", index: 1 },
    { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 5 } },
    { type: "message_stop" },
  ];
}

const sse = (events: Array<Record<string, unknown>>) =>
  events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join("");

interface Received {
  path: string;
  headers: Record<string, string | string[] | undefined>;
  body: string;
}

interface Upstream {
  baseUrl: string;
  port: number;
  received: Received[];
  close(): Promise<void>;
}

/** Bedrock and Vertex AI Claude routes, plus a media file on `/img.png`. */
async function startUpstream(): Promise<Upstream> {
  const received: Received[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = decodeURIComponent((req.url ?? "/").split("?")[0]);
      if (path === "/img.png") {
        res.writeHead(200, { "content-type": "image/png" });
        res.end(Buffer.from(PNG_B64, "base64"));
        return;
      }
      received.push({ path, headers: req.headers, body: Buffer.concat(chunks).toString("utf8") });
      const json = (body: unknown) => {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(body));
      };
      if (path === "/anthropic/v1/messages/count_tokens") {
        if (JSON.parse(received.at(-1)!.body).model.includes("claude-nocount")) {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "unsupported" } }));
          return;
        }
        return json({ input_tokens: 77 });
      }
      if (path.endsWith("/count-tokens") && (path.includes("claude-nocount") || path.includes("claude-opus-5-5"))) {
        res.writeHead(400, { "content-type": "application/json", "x-amzn-errortype": "ValidationException" });
        res.end(JSON.stringify({ message: "The provided model doesn't support counting tokens." }));
        return;
      }
      if (path.endsWith("/count-tokens")) return json({ inputTokens: 42 });
      if (path === "/v1/messages/count_tokens") return json({ input_tokens: 99 });
      if (path.endsWith("/models/count-tokens:rawPredict")) return json({ input_tokens: 17 });
      if (path.endsWith("/invoke")) return json(reply("msg_bdrk_nonstream"));
      if (path.endsWith("/converse-stream")) {
        res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
        res.end(
          eventStream([
            ["messageStart", { role: "assistant" }],
            ["contentBlockDelta", { contentBlockIndex: 0, delta: { text: "ok" } }],
            ["contentBlockStop", { contentBlockIndex: 0 }],
            ["messageStop", { stopReason: "end_turn" }],
            ["metadata", { usage: { inputTokens: 3, outputTokens: 1, totalTokens: 4 }, metrics: { latencyMs: 1 } }],
          ]),
        );
        return;
      }
      if (path.endsWith("/converse"))
        return json({
          output: { message: { role: "assistant", content: [{ text: "ok" }] } },
          stopReason: "end_turn",
          usage: { inputTokens: UNCACHED_IN, outputTokens: 2, totalTokens: UNCACHED_IN + 2 },
          metrics: { latencyMs: 1 },
        });
      if (path.endsWith(":rawPredict")) return json(reply("msg_vrtx_nonstream"));
      if (path.endsWith(":streamRawPredict")) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.end(sse(streamEvents("msg_vrtx_stream", "ok")));
        return;
      }
      if (path.endsWith("/invoke-with-response-stream")) {
        res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream" });
        if (path.includes(THROTTLED_ID)) {
          const events = streamEvents("msg_bdrk_throttled", "partial");
          res.end(
            Buffer.concat([
              ...events.slice(0, 7).map(invokeChunk),
              eventStreamException("throttlingException", { message: "Too many tokens, please wait." }),
            ]),
          );
          return;
        }
        const text = path.includes(GUARDED_ID) ? `the answer is ${FORBIDDEN}` : "ok";
        const events = streamEvents("msg_bdrk_stream", text);
        // Bedrock appends its invocation metrics to `message_stop`.
        events[events.length - 1] = {
          type: "message_stop",
          "amazon-bedrock-invocationMetrics": { inputTokenCount: UNCACHED_IN, outputTokenCount: 5 },
        };
        res.end(Buffer.concat(events.map(invokeChunk)));
        return;
      }
      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ message: `no route ${path}` }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    port: addr.port,
    received,
    close: () =>
      new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

/** A Claude Code shaped turn: earlier thinking replayed with its
