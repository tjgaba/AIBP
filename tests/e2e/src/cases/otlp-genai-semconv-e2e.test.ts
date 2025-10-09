import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { gunzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import {
  startMockOtlp,
  type CapturedSpan,
  type MockOtlp,
} from "../harness/otlp-mock.js";

// E2E: the built-in OTLP exporter's spans follow the released OpenTelemetry
// GenAI semantic conventions (semantic-conventions v1.41.1) and the HTTP
// server span conventions, observed on the raw OTLP/HTTP payload a real
// trace backend receives.
//
// - The inference span is named `{gen_ai.operation.name} {gen_ai.request.model}`,
//   where the model is the one the gateway asked the upstream for — the
//   caller's alias is `aibp.requested_model` — and carries
//   `gen_ai.provider.name`, `server.address` / `server.port`, the caller's
//   request parameters, and usage under the conventions' accounting:
//   `gen_ai.usage.input_tokens` includes every cached token whether the
//   upstream reported its cache inside the prompt count (OpenAI) or beside
//   it (Anthropic), with `gen_ai.usage.cache_read.input_tokens` /
//   `gen_ai.usage.cache_creation.input_tokens` beside it.
// - Success leaves span status unset; a failure sets ERROR with `error.type`
//   on the CLIENT spans, while the SERVER span reports only a 5xx as its
//   own error.
// - The SERVER span is `{method} {route}` with the HTTP server attributes;
//   only the attempt span reads as a GenAI operation.
// - `content_mode: full` exports the captured exchange as
//   `gen_ai.input.messages` / `gen_ai.output.messages` /
//   `gen_ai.system_instructions`.
// - The Datadog exporter's `gen_ai.usage.input_tokens` follows the same
//   accounting.

const CALLER = "sk-otlp-genai-semconv-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const DD_API_KEY = "dd-genai-semconv-key";
const INTAKE_PATH = "/api/v2/logs";

const OPENAI_MODEL = "semconv-openai";
const OPENAI_UPSTREAM_MODEL = "gpt-4o-mini";
const ANTHROPIC_MODEL = "semconv-anthropic";
const ANTHROPIC_UPSTREAM_MODEL = "claude-3-5-haiku-20241022";
const EMBED_MODEL = "semconv-embed";
const EMBED_UPSTREAM_MODEL = "text-embedding-3-small";
const FAILING_MODEL = "semconv-failing";
const REFUSING_MODEL = "semconv-refusing";
const STREAM_MODEL = "semconv-stream";

/** OTLP SpanKind values (opentelemetry-proto trace.proto). */
const KIND_SERVER = 2;
const KIND_CLIENT = 3;
const STATUS_UNSET = 0;
const STATUS_ERROR = 2;

const OPENAI_BODY = {
  id: "chatcmpl-semconv",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "gpt-4o-mini-2024-07-18",
  choices: [
    { index: 0, message: { role: "assistant", content: "semconv reply" }, finish_reason: "stop" },
  ],
  usage: {
    prompt_tokens: 120,
    completion_tokens: 30,
    total_tokens: 150,
    prompt_tokens_details: { cached_tokens: 100, cache_write_tokens: 20 },
    completion_tokens_details: { reasoning_tokens: 12 },
  },
};

const ANTHROPIC_BODY = {
  id: "msg_semconv",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "anthropic reply" }],
  model: ANTHROPIC_UPSTREAM_MODEL,
  stop_reason: "end_turn",
  usage: {
    input_tokens: 10,
    output_tokens: 5,
    cache_read_input_tokens: 300,
    cache_creation_input_tokens: 40,
  },
};

const EMBED_BODY = {
  object: "list",
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2, 0.3] }],
  model: EMBED_UPSTREAM_MODEL,
  usage: { prompt_tokens: 4, total_tokens: 4 },
};

function streamChunk(json: Record<string, unknown>): string {
  return JSON.stringify({
    id: "chatcmpl-semconv-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: OPENAI_UPSTREAM_MODEL,
    ...json,
  });
}

const STREAM_EVENTS = [
  streamChunk({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] }),
  streamChunk({ choices: [{ index: 0, delta: { content: "streamed" }, finish_reason: null }] }),
  streamChunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
  streamChunk({ choices: [], usage: { prompt_tokens: 6, completion_tokens: 2, total_tokens: 8 } }),
  "[DONE]",
];

interface MockDatadog {
  site: string;
  logs: Record<string, unknown>[];
  close(): Promise<void>;
}

async function startMockDatadog(): Promise<MockDatadog> {
  const logs: Record<string, unknown>[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      if (req.method === "POST" && (req.url ?? "").split("?")[0] === INTAKE_PATH) {
        try {
          const parsed: unknown = JSON.parse(gunzipSync(Buffer.concat(chunks)).toString("utf8"));
          if (Array.isArray(parsed)) logs.push(...(parsed as Record<string, unknown>[]));
        } catch {
          // An undecodable body leaves nothing captured; the wait below fails.
        }
      }
      res.statusCode = 202;
      res.end();
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    site: `127.0.0.1:${port}`,
    logs,
    async close() {
      await new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve())));
    },
  };
}

async function waitFor<T>(what: string, probe: () => T | undefined, timeoutMs = 15_000): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const hit = probe();
    if (hit !== undefined) return hit;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`timed out waiting for ${what}`);
