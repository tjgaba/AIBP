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

// E2E regression for AIBP-Cloud#808: a STREAMING /v1/responses 200 must
// emit a UsageEvent. Codex (the OpenAI CLI) talks to /v1/responses and
// always streams, so pre-#808 every successful Codex call was invisible to
// the dashboard Logs and the budget ledger — while a 4xx/5xx on the same
// endpoint still produced a (zero-token) log row. The verbatim streaming
// path returned `usage: None` and never parsed the SSE bytes, so no event
// was emitted at all.
//
// Post-fix: the response stream's Drop guard parses the terminal
// `response.completed` event's `usage` block and emits a UsageEvent at
// end-of-stream — the same end-of-stream emission the Anthropic
// /v1/messages streaming path already does (#245/#790).
//
// Usage telemetry has no cp-api receiver in DP e2e, so — like the
// per-attempt telemetry test (#655) — we observe the emitted field values
// through the per-env OTLP/HTTP fan-out: register a mock OTLP receiver as
// an observability_exporter, drive one streamed request, and assert a span
// carrying the request_id reports the terminal-event token counts.

const CALLER_PLAINTEXT = "sk-issue-808-streaming";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const INPUT_TOKENS = 17;
const OUTPUT_TOKENS = 23;

// Real Responses-API streaming wire shape: created → output_text deltas →
// terminal `response.completed` carrying the authoritative `usage` block
// (nested under `response`), then `[DONE]`.
const STREAM_EVENTS = [
  JSON.stringify({ type: "response.created", response: { id: "resp_808" } }),
  JSON.stringify({ type: "response.output_text.delta", delta: "hello " }),
  JSON.stringify({ type: "response.output_text.delta", delta: "from codex" }),
  JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_808",
      status: "completed",
      usage: {
        input_tokens: INPUT_TOKENS,
        output_tokens: OUTPUT_TOKENS,
        output_tokens_details: { reasoning_tokens: 4 },
        input_tokens_details: { cached_tokens: 5 },
      },
    },
  }),
  "[DONE]",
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
      } catch {
        // ignore malformed bodies — assertions fail on missing spans
      }
      res.statusCode = 200;
      res.end("{}");
