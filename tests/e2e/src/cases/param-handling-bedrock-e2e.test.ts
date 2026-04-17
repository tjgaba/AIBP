import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// Amazon Bedrock handles each request field by the target model's contract.
// OpenAI parameters with no Converse field reach the models whose Bedrock
// request body takes them as `additionalModelRequestFields` members (the
// OpenAI models, Cohere Command R, Jamba), `reasoning_effort` reaches Z.AI GLM
// and turns Nova 2 reasoning off, Titan Multimodal takes `dimensions`, and
// `additionalModelResponseFieldPaths` / `promptVariables` are top-level
// Converse fields. Nothing is rewritten or pre-validated for the upstream: the
// output cap, a request with no turn, a non-Claude JSON schema and
// temperature reach Bedrock as sent, and Bedrock's own error reaches the
// caller. The Chat Completions route keeps `developer` and serves `thinking`,
// `top_k` and `json_object` itself. A value OpenAI's own contract forbids is
// refused naming the field.

const CALLER = "sk-param-bedrock";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const AWS_REFUSAL = "A conversation must start with a user message. Try again with a conversation that starts with a user message.";

type Received = { path: string; headers: Record<string, string>; raw: string; body: any };
type Reply = { status?: number; headers?: Record<string, string>; body: unknown };

const CONVERSE_TEXT = {
  output: { message: { role: "assistant", content: [{ text: "converse answer" }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 },
  metrics: { latencyMs: 5 },
};

const CHAT_COMPLETION = {
  id: "chatcmpl-1",
  object: "chat.completion",
  model: "global.openai.gpt-6.1-sol",
  choices: [{ index: 0, message: { role: "assistant", content: "cc answer" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 9, completion_tokens: 4, total_tokens: 13 },
};

function defaultReply(r: Received): Reply {
  if (r.path.endsWith("/openai/v1/chat/completions")) return { body: CHAT_COMPLETION };
  if (r.path.endsWith("/converse")) return { body: CONVERSE_TEXT };
  if (r.path.endsWith("/invoke")) {
    if (r.body.inputText !== undefined) return { body: { embedding: [0.1, 0.2], inputTextTokenCount: 2 } };
    return {
      body: {
        id: "msg_1",
        type: "message",
        role: "assistant",
        model: "claude",
        content: [{ type: "text", text: "invoke answer" }],
        stop_reason: "end_turn",
        usage: { input_tokens: 5, output_tokens: 2 },
      },
    };
  }
  return { status: 404, body: { message: `no route ${r.path}` } };
}

describe("Amazon Bedrock: request fields by the target's contract", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  const received: Received[] = [];
  let respond: (r: Received) => Reply = defaultReply;

  async function post(path: string, body: Record<string, unknown>, headers: Record<string, string> = {}) {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER}`,
        "x-api-key": CALLER,
        "content-type": "application/json",
        ...headers,
      },
      body: JSON.stringify(body),
    });
    return { status: res.status, text: await res.text() };
  }
  const chat = (body: Record<string, unknown>) => post("/v1/chat/completions", body);

  async function capture<T>(run: () => Promise<T>): Promise<{ result: T; sent: Received[] }> {
    const before = received.length;
    const result = await run();
    return { result, sent: received.slice(before) };
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req: IncomingMessage, res) => {
      let raw = "";
      req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
      req.on("end", () => {
        let body: any = {};
        try {
          body = JSON.parse(raw || "{}");
        } catch {
          body = {};
        }
        const r: Received = {
          path: decodeURIComponent(req.url ?? ""),
          headers: Object.fromEntries(
            Object.entries(req.headers).map(([k, v]) => [k, Array.isArray(v) ? v.join(",") : (v ?? "")]),
          ),
          raw,
          body,
        };
        received.push(r);
        const reply = respond(r);
        res.writeHead(reply.status ?? 200, { "content-type": "application/json", ...(reply.headers ?? {}) });
        res.end(typeof reply.body === "string" ? reply.body : JSON.stringify(reply.body));
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "param-bedrock-pk",
      provider: "bedrock",
