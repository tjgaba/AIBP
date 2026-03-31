import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import OpenAI, { toFile } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { WebSocketServer, type WebSocket as WsSocket } from "ws";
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

// The UsageEvent's `total_tokens` is the total the upstream itself reported,
// stored as received and never computed by the gateway. A row left without it
// while the upstream reported one reads as "this provider reports no total".
//
// Every upstream below reports a total that is deliberately NOT the sum of
// the counters beside it, and a different one per family: a row carrying the
// sum would be a total the gateway computed, and a row carrying another
// family's number would be crossed wiring. The embeddings upstream that
// reports no total is the other half of the contract — the gateway must not
// make one up.

const CALLER = "sk-usage-total-tokens-every-family";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "totaltokens";
const LOGSTORE = "total-tokens";

const M = {
  chat: "tt-chat",
  responses: "tt-responses",
  responsesBridged: "tt-responses-bridged",
  messages: "tt-messages",
  embeddings: "tt-embeddings",
  embeddingsNoTotal: "tt-embeddings-no-total",
  rerank: "tt-rerank",
  transcription: "tt-transcription",
  transcriptionStream: "tt-transcription-stream",
  images: "tt-images",
  realtime: "tt-realtime",
  batch: "tt-batch",
} as const;

const ROUTE = {
  embeddings: { name: "tt-ptr-embeddings", prefix: "/tt-emb" },
  rerank: { name: "tt-ptr-rerank", prefix: "/tt-rerank" },
  images: { name: "tt-ptr-images", prefix: "/tt-img" },
} as const;

const chatCompletion = (prompt: number, completion: number, total: number) => ({
  id: "chatcmpl-tt",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "mock-model",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: prompt, completion_tokens: completion, total_tokens: total },
});

const embeddingList = (usage: Record<string, number>) => ({
  object: "list",
  model: "mock-embed",
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
  usage,
});

const imageResult = (input: number, output: number, total: number) => ({
  created: 1_700_000_000,
  data: [{ b64_json: "aGVsbG8=" }],
  usage: { input_tokens: input, output_tokens: output, total_tokens: total },
});

// CRLF framing, as OpenAI writes a streamed transcription.
const FRAME_END = "\r\n\r\n";
const TRANSCRIPT_FRAMES = [
  `data: ${JSON.stringify({ type: "transcript.text.delta", delta: "hello" })}${FRAME_END}`,
  `data: ${JSON.stringify({
    type: "transcript.text.done",
    text: "hello",
    usage: { type: "tokens", input_tokens: 26, output_tokens: 12, total_tokens: 18 },
  })}${FRAME_END}`,
  `data: [DONE]${FRAME_END}`,
];

/** Mock OpenAI Realtime upstream: one `response.done` per client frame. */
async function startRealtimeUpstream() {
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.on("message", () => {
      socket.send(
        JSON.stringify({
          type: "response.done",
          response: {
            usage: {
              input_tokens: 9,
              output_tokens: 4,
              total_tokens: 21,
              input_token_details: { cached_tokens: 0 },
            },
          },
        }),
      );
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    close: () =>
      new Promise<void>((resolve, reject) => wss.close((e) => (e ? reject(e) : resolve()))),
  };
}

/** Jobs-surface mock whose completed batch output reports a total per line. */
async function startBatchUpstream() {
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "/").split("?")[0];
      const json = (payload: unknown) => {
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(payload));
      };
      if (req.method === "POST" && path === "/v1/files") {
        return json({ id: "file-tt-in", object: "file", purpose: "batch", filename: "in.jsonl" });
      }
      if (req.method === "GET" && path === "/v1/files/file-tt-out/content") {
        res.statusCode = 200;
        res.setHeader("content-type", "application/jsonl");
        const line = (id: string, prompt: number, completion: number, total: number) =>
          JSON.stringify({
            id,
            custom_id: id,
            response: {
              status_code: 200,
              body: {
                model: "gpt-4o-2024-08-06",
                usage: { prompt_tokens: prompt, completion_tokens: completion, total_tokens: total },
              },
            },
          });
        return res.end(`${line("r1", 11, 4, 20)}\n${line("r2", 2, 1, 6)}\n`);
      }
      if (req.method === "POST" && path === "/v1/batches") {
        return json({ id: "batch_tt", object: "batch", status: "validating" });
      }
      if (req.method === "GET" && path === "/v1/batches/batch_tt") {
        return json({
          id: "batch_tt",
          object: "batch",
          status: "completed",
          endpoint: "/v1/chat/completions",
          input_file_id: "file-tt-in",
          output_file_id: "file-tt-out",
        });
      }
      res.statusCode = 404;
      res.end("{}");
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    close: () =>
