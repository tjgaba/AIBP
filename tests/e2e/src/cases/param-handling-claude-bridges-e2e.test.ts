import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// The Claude bridges handle each request field by the target's contract.
// chat → Claude: OpenAI-only fields with no Anthropic slot are dropped, the
// ones with a same-meaning slot are written there, Anthropic-native fields
// go through, and a value OpenAI's contract forbids is refused naming it.
// /v1/messages → chat: Anthropic server tools are not offered as functions,
// `top_k` reaches a target that takes it and no other, and a wrong-typed
// sampling field is refused. Stop reasons and refusals translate both ways,
// reasoning inside an open tool call survives the stream, an Anthropic
// error keeps its own message, the caller's `anthropic-beta` reaches
// Anthropic, and Claude below 4.5 on Vertex AI answers structured output on
// its native route.

const CALLER = "sk-param-claude-bridges";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const UPSTREAM_ERROR = "max_tokens: 9999999 > 8192, which is the maximum allowed";
const VERTEX_OLD_CLAUDE = "claude-3-5-sonnet-v2@20241022";

interface Received {
  path: string;
  headers: Record<string, string | string[] | undefined>;
  body: any;
}

function claudeReply(stopReason: string): Record<string, unknown> {
  return {
    id: "msg_1",
    type: "message",
    role: "assistant",
    model: "claude-sonnet-4-5",
    content: [{ type: "text", text: "ok" }],
    stop_reason: stopReason,
    stop_sequence: null,
    usage: { input_tokens: 3, output_tokens: 1 },
  };
}

function openAiReply(message: Record<string, unknown>, finish: string): Record<string, unknown> {
  return {
    id: "chatcmpl-1",
    object: "chat.completion",
    created: 1_700_000_000,
    model: "gpt-4o",
    choices: [{ index: 0, message: { role: "assistant", ...message }, finish_reason: finish }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  };
}

const chunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  `data: ${JSON.stringify({
    id: "chatcmpl-s",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "gpt-4o",
    choices: [{ index: 0, delta, finish_reason: finish }],
  })}\n\n`;

// A tool call whose arguments straddle a reasoning delta.
const TOOL_WITH_REASONING_STREAM = [
  chunk({ role: "assistant", tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "f", arguments: "{\"a\":" } }] }),
  chunk({ reasoning_content: "thinking mid-call" }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: "1}" } }] }),
  chunk({}, "tool_calls"),
  `data: ${JSON.stringify({ id: "chatcmpl-s", object: "chat.completion.chunk", created: 1, model: "gpt-4o", choices: [], usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 } })}\n\n`,
  "data: [DONE]\n\n",
].join("");

/** Anthropic, OpenAI, Vertex AI and Bedrock routes on one server. */
async function startUpstream() {
  const received: Received[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = decodeURIComponent((req.url ?? "/").split("?")[0]);
      const raw = Buffer.concat(chunks).toString("utf8");
      const body = raw ? JSON.parse(raw) : {};
      received.push({ path, headers: req.headers, body });
      const json = (status: number, payload: unknown) => {
        res.writeHead(status, { "content-type": "application/json" });
        res.end(JSON.stringify(payload));
      };
      const lastText = JSON.stringify(body.messages?.at(-1) ?? "");
      if (path === "/v1/messages" || path === "/v1/messages/count_tokens") {
        if (lastText.includes("FAIL")) {
          return json(400, { type: "error", error: { type: "invalid_request_error", message: UPSTREAM_ERROR } });
        }
        if (path.endsWith("count_tokens")) return json(200, { input_tokens: 5 });
        const stop = /STOP:([a-z_]+)/.exec(lastText)?.[1] ?? "end_turn";
        return json(200, claudeReply(stop));
      }
      if (path === "/v1/chat/completions") {
        if (body.stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(TOOL_WITH_REASONING_STREAM);
          return;
        }
        if (lastText.includes("REFUSE")) return json(200, openAiReply({ content: null, refusal: "I can't help with that." }, "stop"));
        if (lastText.includes("FILTER")) return json(200, openAiReply({ content: "partial" }, "content_filter"));
        return json(200, openAiReply({ content: "ok" }, "stop"));
      }
      if (path.endsWith(":streamRawPredict")) {
        const sse = (event: Record<string, unknown>) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.end(
          [
            sse({ type: "message_start", message: { id: "msg_vs", type: "message", role: "assistant", model: VERTEX_OLD_CLAUDE, content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 7, output_tokens: 0 } } }),
            sse({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
            sse({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "streamed" } }),
            sse({ type: "content_block_stop", index: 0 }),
            sse({ type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 1 } }),
            sse({ type: "message_stop" }),
          ].join(""),
        );
        return;
      }
      if (path.endsWith(":rawPredict")) {
        return json(200, {
          id: "msg_vertex",
          type: "message",
          role: "assistant",
          model: VERTEX_OLD_CLAUDE,
          content: [
            { type: "text", text: "Sure." },
            { type: "tool_use", id: "toolu_json", name: "json_tool_call", input: { city: "Paris" } },
          ],
          stop_reason: "tool_use",
          stop_sequence: null,
          usage: { input_tokens: 7, output_tokens: 4 },
        });
      }
      if (path.endsWith("/converse")) {
        return json(200, {
          output: { message: { role: "assistant", content: [{ text: "ok" }] } },
          stopReason: "end_turn",
          usage: { inputTokens: 3, outputTokens: 1, totalTokens: 4 },
          metrics: { latencyMs: 1 },
        });
      }
      json(404, { message: `no route ${path}` });
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () => new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

function frames(text: string): any[] {
  return text
    .split("\n")
    .filter((l) => l.startsWith("data: "))
    .map((l) => JSON.parse(l.slice(6)));
}

