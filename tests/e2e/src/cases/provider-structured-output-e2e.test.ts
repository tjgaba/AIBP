import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// Structured outputs on the two providers whose chat bridge builds its
// own request shape rather than forwarding an OpenAI body. Both used to
// drop a caller's `response_format` on the floor and answer in prose.
//
//   * Gemini takes `generationConfig.responseMimeType` plus the schema,
//     in `responseJsonSchema` from Gemini 2 onwards and in the older
//     OpenAPI-flavoured `responseSchema` before that.
//   * Bedrock picks by whether the model constrains its own decoding.
//     A Claude 4.5 answers non-streaming over the Anthropic Messages
//     `/invoke` wire, whose control is `output_config.format`. Every
//     other model takes the synthetic `json_tool_call` tool on Converse,
//     and the call it makes is translated back into JSON content.

const CALLER_PLAINTEXT = "sk-provider-structured-output";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PERSON_SCHEMA = {
  type: "object",
  properties: {
    name: { type: "string" },
    nickname: { type: "string" },
  },
  required: ["name"],
};

const RESPONSE_FORMAT = {
  type: "json_schema",
  json_schema: { name: "person", schema: PERSON_SCHEMA, strict: true },
};

const ANSWER = '{"name":"Ada","nickname":"Countess"}';

// The streaming budget bounds the gap between chunks; the request
// budget bounds the whole call. The tool route answers a streaming
// request with ONE non-streaming upstream call, so it has to be
// measured against the second — these three values are what tells the
// two apart.
const STREAM_BUDGET_MS = 400;
const REQUEST_BUDGET_MS = 30_000;
const SLOW_UPSTREAM_MS = 1_200;

interface RecordedRequest {
  path: string;
  body: string;
}

interface RecordingUpstream {
  baseUrl: string;
  received: RecordedRequest[];
  close(): Promise<void>;
}

/**
 * A JSON upstream that answers every route from one reply function,
 * optionally after a delay — which is how a completion slower than one
 * streaming chunk-gap budget is reproduced.
 */
async function startJsonUpstream(
  reply: (path: string) => unknown,
  delayMs = 0,
): Promise<RecordingUpstream> {
  const received: RecordedRequest[] = [];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "/").split("?")[0];
      received.push({ path, body: Buffer.concat(chunks).toString("utf8") });
      const send = () => {
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(reply(path)));
      };
      if (delayMs > 0) setTimeout(send, delayMs);
      else send();
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((e) => (e ? reject(e) : resolve())),
      ),
  };
}

function lastRequest(upstream: RecordingUpstream): {
  path: string;
  body: Record<string, any>;
} {
  const last = upstream.received.at(-1);
  expect(last, "upstream received no request").toBeDefined();
  return { path: last!.path, body: JSON.parse(last!.body) };
}

function chat(app: SpawnedApp, body: unknown): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

describe("chat response_format → Gemini and Bedrock", () => {
  let app: SpawnedApp | undefined;
  let gemini: RecordingUpstream | undefined;
  let bedrock: RecordingUpstream | undefined;
  let slowBedrock: RecordingUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    gemini = await startJsonUpstream(() => ({
      candidates: [
        {
          content: { role: "model", parts: [{ text: ANSWER }] },
          finishReason: "STOP",
        },
      ],
      usageMetadata: {
        promptTokenCount: 7,
        candidatesTokenCount: 11,
        totalTokenCount: 18,
      },
    }));
    // One Bedrock endpoint serves both routes: the Anthropic Messages
    // envelope on `/invoke`, the Converse envelope on `/converse`.
    bedrock = await startJsonUpstream((path) =>
      path.endsWith("/invoke")
        ? {
            id: "msg_bedrock_json",
            type: "message",
            role: "assistant",
            model: "claude-sonnet-4-5-20250929",
            content: [{ type: "text", text: ANSWER }],
            stop_reason: "end_turn",
            usage: { input_tokens: 7, output_tokens: 11 },
          }
        : {
