import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an Azure text-moderation OUTPUT guardrail in its default `window`
// streaming mode, on the routes that hold a streamed response whole —
// /v1/messages and /v1/responses, each native and through the Chat bridge,
// plus passthrough Chat routes.
//
// A block-capable output guardrail has to judge the content before any of it
// reaches the caller, so on each route:
//   - a stream the provider flags is refused with none of it on the wire —
//     not even the clean text the upstream sent ahead of the flagged part;
//   - a clean stream still arrives whole, after the scan.
// Held content is capped by the row's own `max_buffer_bytes`, and what
// happens past it is the row's own `on_buffer_exceeded`:
//   - `fail_closed` refuses the stream and names the row whose cap it
//     outgrew (`blocked_buffer_exceeded`);
//   - `fail_open` releases it unscanned and records the skipped scan as an
//     `output_buffer_exceeded` bypass.
// With several window rows the caps fold: the smallest wins, fail-closed
// unless every row fails open. A chain with a `buffer_full` row takes its
// cap and overflow policy from its `buffer_full` rows alone, on every route
// including chat: a default window row beside a 1 MiB fail-open
// `buffer_full` row does not tighten it to the window default (256 KiB,
// fail-closed).

const CALLER = "sk-window-stream-hold-e2e";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "window-stream-hold-events";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const LEAD = "Here is the first part of the answer. ";
const FLAGGED = "wndholdflaggedphrase";
const CLEAN_TAIL = "Nothing else to add.";

const BLOCK_ROW = "window-azure-block";
const CLOSED_ROW = "window-azure-cap-closed";
const OPEN_ROW = "window-azure-cap-open";
const FOLD_OPEN_ROW = "window-azure-fold-open";
const FOLD_CLOSED_ROW = "window-azure-fold-closed";
const MIXED_FULL_ROW = "mixed-azure-buffer-full";
const MIXED_WINDOW_ROW = "mixed-azure-window-default";
const PASSTHROUGH_AT_CAP_ROUTE = "window-pt-cap-equal";
const PASSTHROUGH_CLOSED_ROUTE = "window-pt-cap-closed";
const PASSTHROUGH_OPEN_ROUTE = "window-pt-cap-open";
const PASSTHROUGH_OPEN_TAIL_ROUTE = "window-pt-cap-open-tail";
const PASSTHROUGH_CLOSED_TAIL_ROUTE = "window-pt-cap-closed-tail";
const PASSTHROUGH_RAW_CLOSED_ROUTE = "window-pt-raw-cap-closed";
const PASSTHROUGH_RAW_OPEN_ROUTE = "window-pt-raw-cap-open";
const PASSTHROUGH_FRAGMENT_CLOSED_ROUTE = "window-pt-fragment-cap-closed";

// 30 pieces of 100 bytes: three times the rows' cap, far under the window.
const CAP = 1_000;
const RAW_HOLD_FACTOR = 128;
const BIG = Array.from({ length: 30 }, (_, i) => `${String(i).padStart(2, "0")}${"w".repeat(98)}`);
// 300 pieces of 1,000 bytes: past the window default (256 KiB), under the
// buffer_full row's 1 MiB.
const HUGE = Array.from({ length: 300 }, (_, i) => `${String(i).padStart(3, "0")}${"h".repeat(997)}`);

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-window-hold",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
const chatEvents = (pieces: string[]) => [
  chatChunk({ role: "assistant" }),
  ...pieces.map((content) => chatChunk({ content })),
  chatChunk({}, "stop"),
  "[DONE]",
];
const WINDOW_OPEN_MARKER = "window-open-marker";
const WINDOW_OPEN_EVENTS = chatEvents([
  ...BIG.slice(0, 5),
  `${WINDOW_OPEN_MARKER}${FLAGGED}${BIG[5]}`,
  ...BIG.slice(6),
]);
const WINDOW_AT_CAP_MARKER = "window-at-cap-marker";
const WINDOW_AT_CAP_EVENTS = chatEvents([
  ...BIG.slice(0, 9),
  `${WINDOW_AT_CAP_MARKER}${"e".repeat(BIG[9]!.length - WINDOW_AT_CAP_MARKER.length)}`,
]);
const WINDOW_TAIL_MARKER = "window-tail-marker";
const WINDOW_TAIL_FRAME = `data: ${chatChunk({ content: `${WINDOW_TAIL_MARKER}${FLAGGED}${"z".repeat(CAP)}` })}`;
const WINDOW_CLOSED_TAIL_MARKER = "window-closed-tail-marker";
const WINDOW_CLOSED_TAIL_FRAME = `data: ${chatChunk({ content: `${WINDOW_CLOSED_TAIL_MARKER}${"z".repeat(CAP)}` })}`;
const WINDOW_RAW_MARKER = "window-raw-keepalive-marker";
const WINDOW_RAW_FRAME = `:${WINDOW_RAW_MARKER}${"k".repeat(RAW_HOLD_FACTOR * CAP)}\n\n`;
const WINDOW_FRAGMENT_MARKER = "window-fragment-marker";
const WINDOW_UNTERMINATED_FRAME = `:${WINDOW_FRAGMENT_MARKER}${"u".repeat(RAW_HOLD_FACTOR * CAP)}`;

const anthropicEvents = (pieces: string[]) => [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_window_hold",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  ...pieces.map((text) =>
    JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text } }),
  ),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 40 } }),
  JSON.stringify({ type: "message_stop" }),
];

const responsesEvents = (pieces: string[]) => [
  JSON.stringify({
    type: "response.created",
    response: { id: "resp_window_hold", object: "response", status: "in_progress", model: "gpt-4o-mini", output: [] },
  }),
  ...pieces.map((delta) =>
    JSON.stringify({
      type: "response.output_text.delta",
      item_id: "msg_window_hold",
      output_index: 0,
      content_index: 0,
      delta,
    }),
  ),
  JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_window_hold",
      object: "response",
      status: "completed",
      model: "gpt-4o-mini",
      output: [],
      usage: { input_tokens: 5, output_tokens: 40, total_tokens: 45 },
    },
  }),
];

// Azure Content Safety `text:analyze`: severity 6 in Violence for text that
// carries the flagged phrase, 0 otherwise.
async function startMockAzure(): Promise<{ url: string; close: () => Promise<void> }> {
  const server: Server = createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      const text = (JSON.parse(body || "{}") as { text?: string }).text ?? "";
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          categoriesAnalysis: [
            { category: "Hate", severity: 0 },
            { category: "Violence", severity: text.includes(FLAGGED) ? 6 : 0 },
          ],
          blocklistsMatch: [],
        }),
      );
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

type Variant = "block" | "clean" | "closed" | "open" | "fold" | "mixed";
const variants = ["block", "clean", "closed", "open", "fold", "mixed"] as const;
const piecesFor = (v: Variant) =>
  v === "block" ? [LEAD, FLAGGED, CLEAN_TAIL] : v === "clean" ? [LEAD, CLEAN_TAIL] : v === "mixed" ? HUGE : BIG;

interface EnforcedHit {
  guardrail_name: string;
  hook: string;
  action: string;
}

describe("a window-mode output guardrail holds a streamed response it cannot release by window", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let azure: { url: string; close: () => Promise<void> } | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const passthroughUpstreams = new Map<string, OpenAiUpstream>();
  let etcdReachable = false;
