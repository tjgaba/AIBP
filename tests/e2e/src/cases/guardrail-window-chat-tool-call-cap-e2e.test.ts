import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  ProxyClient,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed /v1/chat/completions response under a `window`-mode output
// guardrail, where the model streams tool-call arguments. Every window scan
// re-reads the tool-call text collected so far, so that text is held under the
// row's own `max_buffer_bytes`, and outgrowing it is a buffer trip that
// follows the row's `on_buffer_exceeded`:
//   - `fail_closed` refuses the stream and names the row
//     (`blocked_buffer_exceeded`);
//   - `fail_open` lets the unscanned remainder through and records the
//     `output_buffer_exceeded` bypass.
// It is never truncated silently.

const CALLER = "sk-window-chat-tool-cap-e2e";
const CREDENTIAL_REF = "mock";
const LOGSTORE = "window-chat-tool-cap-events";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const CLOSED_ROW = "window-chat-tool-cap-closed";
const OPEN_ROW = "window-chat-tool-cap-open";

// 30 argument pieces of 100 bytes: three times the rows' cap. No assistant
// content, so no window fills and the tool-call chunks stay held.
const CAP = 1_000;
const ARGS = Array.from({ length: 30 }, (_, i) => `${String(i).padStart(2, "0")}${"a".repeat(98)}`);

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-window-tool-cap",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
const toolCallEvents = [
  chatChunk({
    role: "assistant",
    tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "lookup", arguments: "" } }],
  }),
  ...ARGS.map((a) => chatChunk({ tool_calls: [{ index: 0, function: { arguments: a } }] })),
  chatChunk({}, "tool_calls"),
  "[DONE]",
];

// Azure Content Safety `text:analyze` that finds nothing.
async function startMockAzure(): Promise<{ url: string; close: () => Promise<void> }> {
  const server: Server = createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ categoriesAnalysis: [{ category: "Violence", severity: 0 }], blocklistsMatch: [] }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
