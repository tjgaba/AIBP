import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// Vertex's native Gemini wire (`:generateContent` / `:streamGenerateContent`)
// handles each request field by Gemini's contract. OpenAI sampling fields reach
// their `generationConfig` slots as sent, `reasoning_effort` becomes each
// generation's thinking setting, `service_tier` the PayGo tier header, and an
// `allowed_tools` subset a restricted forced call. Every candidate comes back
// as a choice with its logprobs, and a blocked prompt finishes as
// `content_filter`. A `custom` tool has no Gemini declaration and is dropped,
// while a value OpenAI's own contract forbids is refused naming the field.

const CALLER = "sk-param-vertex-gemini";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

type Received = { path: string; headers: IncomingMessage["headers"]; body: any };
type Reply = { json?: unknown; sse?: unknown[] };

const USAGE = { promptTokenCount: 5, candidatesTokenCount: 2, totalTokenCount: 7 };
const TEXT_REPLY = {
  candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }],
  usageMetadata: USAGE,
};
const TEXT_FRAMES = [TEXT_REPLY];

function logprobsResult(token: string) {
  return {
    chosenCandidates: [{ token, logProbability: -0.25 }],
    topCandidates: [{ candidates: [{ token, logProbability: -0.25 }, { token: "z", logProbability: -3 }] }],
  };
}

function openAiLogprobs(token: string) {
  const bytes = [...Buffer.from(token, "utf8")];
  return {
    content: [
      {
        token,
        logprob: -0.25,
        bytes,
        top_logprobs: [
          { token, logprob: -0.25, bytes },
          { token: "z", logprob: -3, bytes: [122] },
        ],
      },
    ],
  };
}

const WEATHER = {
  type: "function",
  function: {
    name: "get_weather",
    parameters: {
      type: "object",
      properties: { city: { type: "string" } },
      required: ["city"],
      additionalProperties: false,
    },
  },
};
const NOW = { type: "function", function: { name: "now" } };
const HI = [{ role: "user", content: "hi" }];

describe("Vertex Gemini: request fields by the target's contract", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  const received: Received[] = [];
  let respond: (r: Received) => Reply = () => ({ json: TEXT_REPLY, sse: TEXT_FRAMES });

  async function post(path: string, body: Record<string, unknown>) {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "x-api-key": CALLER,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    return { status: res.status, text: await res.text() };
  }

  /** Run `fn` and return its result with the upstream requests it caused. */
  async function capture<T>(fn: () => Promise<T>): Promise<{ result: T; sent: Received[] }> {
    const before = received.length;
    const result = await fn();
    return { result, sent: received.slice(before) };
  }

  const chat = (body: Record<string, unknown>) => post("/v1/chat/completions", body);
  const skip = (ctx: { skip: () => void }) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return true;
    }
    return false;
  };
  const sseData = (raw: string): any[] =>
    raw
      .split(/\r?\n/)
      .filter((l) => l.startsWith("data: ") && !l.includes("[DONE]"))
      .map((l) => JSON.parse(l.slice(6)));

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const r: Received = {
          path: (req.url ?? "/").split("?")[0],
          headers: req.headers,
          body: JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}"),
        };
        received.push(r);
        const reply = respond(r);
        res.statusCode = 200;
        if (r.path.endsWith(":streamGenerateContent")) {
          res.setHeader("content-type", "text/event-stream");
          res.end((reply.sse ?? []).map((f) => `data: ${JSON.stringify(f)}\r\n\r\n`).join(""));
          return;
        }
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(reply.json));
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");

