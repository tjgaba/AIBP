import { createHash, randomUUID } from "node:crypto";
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

// E2E: a streamed response refused because it outgrew the output
// guardrail's hold-back cap under `on_buffer_exceeded: fail_closed` names
// the row whose cap it outgrew (#1029).
//
// The event already said `guardrail_blocked: true`. What an operator could
// not tell from it was WHICH row refused and WHY — a policy match calls for
// tuning the policy, a response that outgrew the scan buffer calls for
// raising the cap. The exported `guardrail_enforced_hits` entry answers
// both: the row, on `output`, with `action: "blocked_buffer_exceeded"`.
//
// Every route that holds a stream back is driven: chat, /v1/messages native
// and bridged, /v1/responses native and bridged, and a passthrough route.
// Each is governed by TWO output rows, and the one with the looser cap runs
// first in chain order — so naming the chain's first member, or the larger
// cap, names the wrong row. A third case covers a kind that has no
// `max_buffer_bytes` of its own and holds back under the default cap.
//
// The same trip under `on_buffer_exceeded: fail_open` refuses nothing: what
// was held goes out unscanned. That is a bypass, and each path records it as
// `guardrail_bypassed_reason: "output_buffer_exceeded"` — without it the row
// looks exactly like a response the guardrail screened.

const KEY = "sk-buffer-cap-enforced-hit-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "buffer-cap-enforced-hit";

const LOOSE = "cap-loose-runs-first";
const TIGHT = "cap-tight-runs-second";
const DEFAULT_CAP_ROW = "cap-default-keyword";
const ROUTE = "cap-passthrough";
const OPEN_ROW = "cap-fail-open";
const OPEN_ROUTE = "cap-open-passthrough";
const TAIL_ROUTE = "cap-tail-passthrough";
const OPEN_TAIL_ROUTE = "cap-open-tail-passthrough";
const CUMULATIVE_TAIL_ROUTE = "cap-cumulative-tail-passthrough";
const OPEN_CUMULATIVE_TAIL_ROUTE = "cap-open-cumulative-tail-passthrough";
const COMPLETE_FRAME_ROUTE = "cap-complete-frame-passthrough";

// 30 pieces of 100 bytes: three times the tight cap, far under the loose one.
const TIGHT_CAP = 1_000;
const LOOSE_CAP = 100_000;
const PIECES = Array.from({ length: 30 }, (_, i) => `${String(i).padStart(2, "0")}${"t".repeat(98)}`);
// Past the 256 KiB default cap a kind without `max_buffer_bytes` holds under.
const BIG_PIECES = Array.from({ length: 300 }, (_, i) => `${String(i).padStart(3, "0")}${"b".repeat(997)}`);

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-cap",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
const chatStream = (pieces: string[]) => [
  chatChunk({ role: "assistant" }),
  ...pieces.map((p) => chatChunk({ content: p })),
  chatChunk({}, "stop"),
  "[DONE]",
];

const ANTHROPIC_STREAM = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_cap",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  ...PIECES.map((p) =>
    JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: p } }),
  ),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 40 } }),
  JSON.stringify({ type: "message_stop" }),
];

const RESPONSES_STREAM = [
  JSON.stringify({
    type: "response.created",
    response: { id: "resp_cap", object: "response", status: "in_progress", model: "gpt-4o-mini", output: [] },
  }),
  ...PIECES.map((p) =>
    JSON.stringify({
      type: "response.output_text.delta",
      item_id: "msg_cap",
      output_index: 0,
      content_index: 0,
      delta: p,
    }),
  ),
  JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_cap",
      object: "response",
      status: "completed",
      model: "gpt-4o-mini",
      output: [],
      usage: { input_tokens: 5, output_tokens: 40, total_tokens: 45 },
    },
  }),
];

// A passthrough stream whose last frame never ends: a short answer, then an
// oversized JSON frame deliberately split before its closing bytes. The
// first piece exceeds the raw bound (128 × the tight cap), so the relay must
// make its buffer-cap decision without decoding an incomplete SSE payload.
const TAIL_MARKER = "tail-marker";
const UNTERMINATED_TAIL_JSON = JSON.stringify({
  id: `${TAIL_MARKER}-${"k".repeat(200_000)}`,
  object: "chat.completion.chunk",
  choices: [],
});
const UNTERMINATED_TAIL_STREAM = [
  `data: ${chatChunk({ role: "assistant" })}\n\n`,
  `data: ${chatChunk({ content: PIECES[0] })}\n\n`,
  `data: ${UNTERMINATED_TAIL_JSON.slice(0, 150_000)}`,
  UNTERMINATED_TAIL_JSON.slice(150_000),
];

// This malformed frame is fully terminated, so the SSE splitter returns it
// without an overflow marker. Its raw bytes still exceed the hold-back cap
// and must be rejected before any JSON parsing or guardrail extraction.
