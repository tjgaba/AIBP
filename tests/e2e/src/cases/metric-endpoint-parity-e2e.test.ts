import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { join } from "node:path";
import { WebSocketServer, type WebSocket as WsSocket } from "ws";
import { WebSocket } from "undici";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startA2aUpstream,
  startMcpUpstream,
  waitConfigPropagation,
  type A2aUpstream,
  type McpUpstream,
  type MetricSample,
  type SpawnedApp,
} from "../harness/index.js";

// Every client-facing proxy route emits every per-request metric family,
// unless the quantity the family measures does not exist on that route
// (AIBP-Cloud#1935). The table below is that contract: one row per route
// (and per streaming variant), naming every family the route must move.
//
// A NEW ROUTE NEEDS A ROW. `every registered route has a row` reads the
// route list out of `build_router` and fails until it does, and the row's
// family list is where a family a route legitimately lacks is declared —
// by leaving it out, with the reason beside the row.

const CALLER = "sk-metric-parity-caller";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

/** A per-request family and how its samples are matched for one row. */
type Family =
  | "proxy_requests"
  | "llm_requests"
  | "e2e_downstream"
  | "e2e_upstream"
  | "ttft"
  | "tokens"
  | "deployment"
  | "ratelimit_remaining";

interface Row {
  /** The router's path template this row drives. */
  route: string;
  /** What the row is called in failure messages. */
  name: string;
  /** The metric `endpoint` label the route records under. */
  endpoint: string;
  /** The model the row's model-keyed families attribute to, if any. */
  model?: string;
  families: Family[];
  drive: () => Promise<void>;
}

const REQUEST = ["proxy_requests", "e2e_downstream"] as const;
const LLM = [...REQUEST, "llm_requests"] as const;
/** A model route whose terminal attempt was dispatched. */
const MODEL_ROUTE = [...LLM, "e2e_upstream", "deployment", "ratelimit_remaining"] as const;

// ── Mock upstream: one server answering every OpenAI-shaped path ─────────────

const MP4 = "MP4-metric-parity";
const SPEECH = "ID3-metric-parity-audio";
const BATCH_OUTPUT =
  [
    { custom_id: "r1", response: { status_code: 200, body: { model: "gpt-4o", usage: { prompt_tokens: 11, completion_tokens: 4 } } } },
  ]
    .map((l) => JSON.stringify(l))
    .join("\n") + "\n";

function sse(res: ServerResponse, frames: string[]) {
  res.statusCode = 200;
  res.setHeader("content-type", "text/event-stream");
  for (const f of frames) res.write(f);
  res.end();
}

const data = (v: unknown) => `data: ${typeof v === "string" ? v : JSON.stringify(v)}\n\n`;
const event = (type: string, v: unknown) => `event: ${type}\ndata: ${JSON.stringify(v)}\n\n`;

async function startUpstream(): Promise<{ baseUrl: string; close(): Promise<void> }> {
  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      let body: any = {};
      try {
        body = raw ? JSON.parse(raw) : {};
      } catch {
        body = {};
      }
      const path = (req.url ?? "/").split("?")[0]!.replace(/^\/v1(?=\/)/, "");
      const json = (status: number, payload: unknown) => {
        res.statusCode = status;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(payload));
      };
      const method = req.method ?? "GET";

      if (path === "/chat/completions") {
        if (body.stream) {
          return sse(res, [
            data({ id: "c1", object: "chat.completion.chunk", model: "gpt-4o", choices: [{ index: 0, delta: { role: "assistant", content: "hi" }, finish_reason: null }] }),
            data({ id: "c1", object: "chat.completion.chunk", model: "gpt-4o", choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } }),
            data("[DONE]"),
          ]);
        }
        return json(200, {
          id: "c1",
          object: "chat.completion",
          created: 0,
          model: "gpt-4o",
          choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
        });
      }
      if (path === "/completions") {
        return json(200, {
          id: "cmpl-1",
          object: "text_completion",
          created: 0,
          model: "gpt-3.5-turbo-instruct",
          choices: [{ index: 0, text: "hi", finish_reason: "stop", logprobs: null }],
          usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
        });
      }
      if (path === "/embeddings") {
        return json(200, {
          object: "list",
          model: "text-embedding-3-small",
          data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
          usage: { prompt_tokens: 5, total_tokens: 5 },
        });
      }
      if (path === "/images/generations" || path === "/images/edits") {
        return json(200, {
          created: 0,
          data: [{ b64_json: "aGk=" }],
          usage: { input_tokens: 5, output_tokens: 7, total_tokens: 12 },
        });
      }
      if (path === "/rerank") {
        return json(200, {
          results: [{ index: 0, relevance_score: 0.9 }],
          usage: { total_tokens: 9 },
        });
      }
      if (path === "/systemone") {
        return json(200, {
          model: "jev-1",
          answers: { is_bug: { type: "noul", noul: 0.9 } },
          usage: { input_tokens: 30, output_tokens: 4 },
        });
      }
      if (path === "/decisions") {
        return json(200, {
          model: "gpt-6-luna",
          answers: [{ type: "predicate", name: "is_bug", probability: 0.9 }],
          usage: { input_tokens: 30, output_tokens: 4, total_tokens: 34 },
        });
      }
      if (path === "/responses") {
        const response = {
          id: "resp_1",
          object: "response",
          created_at: 0,
          status: "completed",
          model: "gpt-4o",
          output: [{ id: "msg_1", type: "message", role: "assistant", content: [{ type: "output_text", text: "hi" }] }],
          usage: { input_tokens: 5, output_tokens: 2, total_tokens: 7 },
        };
        if (body.stream) {
          return sse(res, [
            event("response.created", { type: "response.created", response: { ...response, status: "in_progress", output: [], usage: null } }),
            event("response.output_text.delta", { type: "response.output_text.delta", item_id: "msg_1", output_index: 0, content_index: 0, delta: "hi" }),
            event("response.completed", { type: "response.completed", response }),
          ]);
        }
        return json(200, response);
      }
      if (path === "/messages/count_tokens") {
        return json(200, { input_tokens: 42 });
      }
      if (path === "/messages") {
        if (body.stream) {
          return sse(res, [
            event("message_start", { type: "message_start", message: { id: "msg_1", type: "message", role: "assistant", content: [], model: "claude-x", stop_reason: null, usage: { input_tokens: 5, output_tokens: 0 } } }),
            event("content_block_start", { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
            event("content_block_delta", { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hi" } }),
            event("content_block_stop", { type: "content_block_stop", index: 0 }),
            event("message_delta", { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 2 } }),
            event("message_stop", { type: "message_stop" }),
          ]);
        }
        return json(200, {
          id: "msg_1",
          type: "message",
          role: "assistant",
          model: "claude-x",
          content: [{ type: "text", text: "hi" }],
          stop_reason: "end_turn",
          usage: { input_tokens: 5, output_tokens: 2 },
        });
      }
      if (path === "/audio/transcriptions" || path === "/audio/translations") {
        if (/name="stream"\r\n\r\ntrue/.test(raw)) {
          return sse(res, [
            data({ type: "transcript.text.delta", delta: "hi" }),
            data({ type: "transcript.text.done", text: "hi", usage: { type: "tokens", input_tokens: 6, output_tokens: 2, total_tokens: 8 } }),
            data("[DONE]"),
          ]);
        }
        return json(200, { text: "hi", usage: { type: "tokens", input_tokens: 6, output_tokens: 2, total_tokens: 8 } });
      }
      if (path === "/audio/speech") {
        res.statusCode = 200;
        res.setHeader("content-type", "audio/mpeg");
        return res.end(SPEECH);
      }
      const video = (status: string) => ({
        id: "video_par_1",
        object: "video",
        model: "sora-2",
        status,
        progress: status === "completed" ? 100 : 0,
        created_at: 1770000000,
      });
      if (method === "POST" && path === "/videos") return json(200, video("queued"));
      if (method === "GET" && path === "/videos/video_par_1") return json(200, video("completed"));
      if (method === "GET" && path === "/videos/video_par_1/content") {
        res.statusCode = 200;
        res.setHeader("content-type", "video/mp4");
        return res.end(MP4);
      }
      // Files / batches / fine-tuning.
      if (method === "POST" && path === "/files") {
        return json(200, { id: "file-par-in", object: "file", purpose: "batch", filename: "in.jsonl", bytes: 1 });
      }
      if (method === "GET" && path === "/files") return json(200, { object: "list", data: [] });
      if (method === "GET" && path === "/files/file-par-out/content") {
        res.statusCode = 200;
        res.setHeader("content-type", "application/jsonl");
        return res.end(BATCH_OUTPUT);
      }
      if (method === "GET" && /^\/files\/[^/]+\/content$/.test(path)) {
        res.statusCode = 200;
