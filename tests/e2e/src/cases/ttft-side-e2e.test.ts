import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  sumMetric,
  waitConfigPropagation,
  type MetricSample,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the two TTFT metrics carry `side`. `upstream` is the attempt's wait
// for the upstream's first frame; `downstream` is what the caller waited
// for, from the gateway receiving the request to the first frame handed to
// the client. An input guardrail runs before the attempt starts, so its cost
// must land on the downstream side only — that is what this spec drives,
// on every streaming endpoint that records TTFT.

const KEY = "sk-ttft-side-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

/** How long the input guardrail's provider takes to answer. */
const GUARDRAIL_DELAY_MS = 600;
const D = GUARDRAIL_DELAY_MS / 1000;

const REQUEST_TTFT = "aibp_request_ttft_seconds";
const DETAILED_TTFT = "aibp_llm_time_to_first_token_seconds";

/** green-cip stand-in that passes everything, GUARDRAIL_DELAY_MS late. */
async function startSlowAliyun(): Promise<{ baseUrl: string; close(): Promise<void> }> {
  const server: Server = createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      setTimeout(() => {
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        res.end(
          JSON.stringify({
            Code: 200,
            Message: "OK",
            RequestId: "slow",
            Data: { RiskLevel: "none", Result: [] },
          }),
        );
      }, GUARDRAIL_DELAY_MS);
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve())),
      ),
  };
}

const CHAT_EVENTS = [
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}',
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}',
  "[DONE]",
];

const MESSAGES_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_side",
      type: "message",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 3, output_tokens: 1 },
    },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hi" } }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 1 } }),
  JSON.stringify({ type: "message_stop" }),
];

const RESPONSES_EVENTS = [
  JSON.stringify({ type: "response.created", response: { id: "resp-side", model: "gpt-4o-mini" } }),
  JSON.stringify({ type: "response.output_text.delta", delta: "hi" }),
  JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp-side",
      status: "completed",
      model: "gpt-4o-mini",
