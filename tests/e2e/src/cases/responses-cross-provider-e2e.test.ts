import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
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

// E2E for AIBP-Cloud#825: the OpenAI Responses API (`POST /v1/responses`)
// must work against a non-OpenAI backend. The `codex` CLI speaks only the
// Responses API; pointing it at an Anthropic model (e.g. `opus-4.7`) used to
// return a hard 400 ("model ... is not an OpenAI provider; /v1/responses
// requires OpenAI"). The gateway now bridges the Responses request through
// the canonical ChatFormat to the Anthropic Messages upstream and re-encodes
// the reply back into the Responses-API shape — non-streaming JSON and
// streaming SSE — and translates the agent-loop tool history so multi-turn
// tool calls round-trip.

const CALLER_PLAINTEXT = "sk-issue-825-xprovider";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Anthropic Messages non-streaming reply (text).
const ANTHROPIC_NONSTREAM = {
  id: "msg_xprov_ns",
  type: "message",
  role: "assistant",
  model: "claude-3-haiku-20240307",
  content: [{ type: "text", text: "Hello from Claude" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 11, output_tokens: 7 },
};

const STREAM_INPUT_TOKENS = 12;
const STREAM_OUTPUT_TOKENS = 5;

// Anthropic Messages streaming wire shape (data-only; the mock writes the
// `data:` line). The DP parses by the JSON `type`.
const ANTHROPIC_STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_xprov_s",
      type: "message",
      role: "assistant",
      model: "claude-3-haiku-20240307",
      content: [],
      usage: { input_tokens: STREAM_INPUT_TOKENS, output_tokens: 0 },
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
    delta: { type: "text_delta", text: "Hi from Claude" },
  }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({
    type: "message_delta",
    delta: { stop_reason: "end_turn" },
    usage: { output_tokens: STREAM_OUTPUT_TOKENS },
  }),
  JSON.stringify({ type: "message_stop" }),
];

interface OtlpReceiver {
  url: string;
  spanAttrs: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spanAttrs: Array<Record<string, string>> = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      try {
        const body = JSON.parse(raw);
        for (const rs of body.resourceSpans ?? []) {
          for (const ss of rs.scopeSpans ?? []) {
            for (const span of ss.spans ?? []) {
              const attrs: Record<string, string> = {};
              for (const a of span.attributes ?? []) {
                const v = a.value ?? {};
                attrs[a.key] =
                  v.stringValue ?? String(v.intValue ?? v.boolValue ?? "");
              }
              spanAttrs.push(attrs);
            }
          }
        }
      } catch (err) {
        // Surface malformed OTLP so a decode bug is obvious rather than only
        // showing up later as a missing-span assertion failure.
        console.error("OTLP receiver failed to parse body:", err);
      }
      res.statusCode = 200;
      res.end("{}");
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}/v1/traces`,
    spanAttrs,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

async function collectUsageSpans(
  recv: OtlpReceiver,
  requestId: string,
  timeoutMs = 10_000,
): Promise<Array<Record<string, string>>> {
  const matches = () =>
    recv.spanAttrs.filter(
      (a) =>
