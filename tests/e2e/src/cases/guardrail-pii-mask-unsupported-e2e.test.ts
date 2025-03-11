import { createHash, randomUUID } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type A2aUpstream,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a `kind: pii` mask rule on a surface that has no channel to write a
// mask back is reported, not silent.
//
// A passthrough route relays the caller's body and the provider's reply as
// bytes, and so do a job's body, a realtime frame, an A2A message and a video
// prompt. A mask rule that matches there cannot rewrite
// anything: the content is forwarded unmodified. Before this, the enforcing
// row left no trace at all — the event read exactly like a request with no
// PII in it — and the monitor row previewed `would_mask`, promising a
// redaction that enforcing it would never perform.
//
// Two env-scoped rows with the same email rule govern every surface here, one
// enforcing and one in monitor mode, so each request answers both halves:
//   - enforce: `guardrail_enforced_hits` carries `mask_unsupported` with the
//     detector counts, `guardrail_blocked` stays false, and
//     `redacted_entity_counts` stays empty — nothing was redacted;
//   - monitor: `guardrail_monitor_hits` carries `would_mask_unsupported`,
//     never `would_mask`.
// Each surface's row is found by a field independent of the ones under test.

const KEY = "sk-pii-mask-unsupported-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "pii-mask-unsupported";

const ENFORCE = "pmu-enforce";
const MONITOR = "pmu-monitor";
const ROUTE = "pmu-tunnel";
const STREAM_ROUTE = "pmu-stream-tunnel";
const AGENT = "pmu-a2a";

// Two addresses in every caller-authored body, one in every provider reply,
// so a count that merely says "something matched" cannot pass.
const IN_A = "alice@example.com";
const IN_B = "bob@example.com";
const OUT = "carol@example.com";
const PROMPT = `write to ${IN_A} and ${IN_B}`;
const REPLY = `ask ${OUT}`;

const chatReply = {
  id: "chatcmpl-pmu",
  object: "chat.completion",
  model: "gpt-4o",
  choices: [{ index: 0, message: { role: "assistant", content: REPLY }, finish_reason: "stop" }],
  usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
};
const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-pmu",
    object: "chat.completion.chunk",
    model: "gpt-4o",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });

interface Hit {
  guardrail_name: string;
  hook: string;
  action: string;
  counts?: Record<string, number>;
}

interface RealtimeUpstream {
  port: number;
  close(): Promise<void>;
}

/** Answers every client frame with a `response.done` that carries PII. */
async function startRealtimeUpstream(): Promise<RealtimeUpstream> {
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.on("message", () => {
      socket.send(
        JSON.stringify({
          type: "response.done",
          response: {
            output: [{ type: "message", content: [{ type: "text", text: REPLY }] }],
            usage: { input_tokens: 2, output_tokens: 1 },
          },
        }),
      );
    });
  });
