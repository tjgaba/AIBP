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

// E2E: `upstream_ttft_ms` stops on the FIRST streamed frame of any type
// (AIBP-Cloud#1225, both rounds).
//
// The clock deliberately uses the industry convention — LiteLLM's
// `completion_start_time` and caller-side gateways (istio/Higress-class
// AI gateways) all stamp the first response chunk, whatever it carries.
// A "generated output only" predicate looked more truthful but made the
// figure structurally incomparable: a hidden-reasoning upstream that
// streams nothing it considers output while thinking (Azure GPT-5.x on
// /v1/responses without reasoning summaries) pushed our TTFT to the END
// of the thinking phase (23,595 ms on a 23,903 ms attempt) while the
// gateway in front measured the same request's first frame at 2,822 ms —
// an inversion customers keep filing as a bug. Frame types no whitelist
// anticipated (each provider adds its own) reopen that gap forever; the
// first-frame convention closes it by construction.
//
// Asserted per inbound protocol, since the stamp lives at five sites
// across the handler family (chat, /v1/messages native + bridge,
// /v1/responses native + bridge).

const CALLER_PLAINTEXT = "sk-ttft-first-frame-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** Inter-chunk gap. */
const GAP_MS = 300;
/** Delay before the first SSE event, so a correct TTFT is measurably > 0. */
const LEAD_MS = 250;
/** Frames streamed between the stream opener and the first visible output. */
const QUIET_FRAMES = 6;
/**
 * When the first visible-output frame lands — what a generated-output
 * predicate reports. A first-frame TTFT sits at LEAD_MS instead, so the
 * midpoint separates the two by a wide margin either way.
 */
const OUTPUT_STARTS_MS = LEAD_MS + (QUIET_FRAMES + 1) * GAP_MS;

interface OtlpReceiver {
  url: string;
  spans: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spans: Array<Record<string, string>> = [];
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
              spans.push(attrs);
            }
          }
        }
      } catch {
        // ignore malformed bodies — assertions fail on missing spans
      }
      res.statusCode = 200;
      res.end("{}");
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}/v1/traces`,
    spans,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

async function waitForSpan(
  recv: OtlpReceiver,
  requestId: string,
  timeoutMs = 10_000,
): Promise<Record<string, string>> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    // Attempt carriers only: since AIBP-Cloud#1279 the export also ships
    // the trace's structural SERVER / logical spans, which share
    // `aibp.request_id` but carry no per-attempt usage attributes.
    const hit = recv.spans.find(
      (a) =>
        a["aibp.request_id"] === requestId &&
        a["aibp.attempt_index"] !== undefined,
    );
    if (hit) return hit;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`no usage span for request_id=${requestId}`);
}

function chatChunk(delta: unknown): string {
  return JSON.stringify({
    id: "chatcmpl-ttft-first-frame",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: null }],
  });
}

const CHAT_TERMINAL = JSON.stringify({
  id: "chatcmpl-ttft-first-frame",
  object: "chat.completion.chunk",
  created: 1,
  model: "gpt-4o-mini",
  choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
  usage: { prompt_tokens: 5, completion_tokens: 8, total_tokens: 13 },
});

/**
 * OpenAI's opener (a role-only frame carrying no output) followed by a
 * long quiet phase, then the visible answer. The opener is the frame a
 * front-side gateway stamps, so the clock must stop there — waiting for
 * the first visible output re-opens the customer's inversion.
 */
function openerThenQuietThenContent(quietFrames = QUIET_FRAMES): string[] {
  return [
    chatChunk({ role: "assistant", content: "" }),
    ...Array.from({ length: quietFrames }, (_, i) =>
      chatChunk({ content: null, reasoning_content: `think${i} ` }),
    ),
    chatChunk({ content: "answer " }),
    chatChunk({ content: "here" }),
    CHAT_TERMINAL,
    "[DONE]",
  ];
}

/**
 * Gap for the chat-opener case, where the discriminating distance is a
 * single frame: the opener at LEAD_MS vs the first reasoning delta one
 * gap later. Wide, so the assertion `ttft < LEAD_MS + CHAT_GAP_MS`
 * separates the two stamps by a full 900 ms rather than scheduler
 * noise.
 */
const CHAT_GAP_MS = 900;

/**
 * The Azure GPT-5.x /v1/responses shape from the second #1225 report:
 * `response.created` arrives with the headers, the whole thinking phase
 * emits only bookkeeping events (no reasoning summaries on that
 * deployment), and the visible output lands as a late burst just before
 * `response.completed`.
 */
function responsesSilentThinkingStream(): string[] {
  return [
    JSON.stringify({ type: "response.created", response: { id: "resp_ttft" } }),
    JSON.stringify({
      type: "response.output_item.added",
      output_index: 0,
      item: { type: "reasoning", id: "rs_ttft", summary: [] },
    }),
    ...Array.from({ length: QUIET_FRAMES - 1 }, () =>
      JSON.stringify({ type: "response.in_progress", response: { id: "resp_ttft" } }),
