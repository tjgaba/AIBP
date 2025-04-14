import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStream,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the Amazon Bedrock provider against a mock bedrock-runtime host.
//
// - Grok and OpenAI GPT 5.6+ addressed through a cross-region inference
//   profile are served by bedrock-runtime's OpenAI-compatible Chat
//   Completions endpoint (SigV4-signed), and fall back to Converse when the
//   request needs something only Converse offers.
// - Converse requests follow the chat request: alternating roles, stop
//   sequences, the output cap, `response_format`, `reasoning_effort` per
//   publisher, Bedrock-native request blocks, model-specific fields, media
//   inside tool results, and ARN model ids.
// - The caller receives the upstream's own error message, on Bedrock and on
//   the other bridges.
// - `x-amzn-requestid` is the recorded provider request id.
// - Cohere embeddings take the caller's `input_type`.

const CALLER = "sk-bedrock-converse-cc-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const PNG_1PX =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

type Received = { path: string; headers: Record<string, string>; raw: string; body: any };
type Reply = { status?: number; headers?: Record<string, string>; body: unknown };
type Responder = (r: Received) => Reply;

const CONVERSE_TEXT = (text: string) => ({
  output: { message: { role: "assistant", content: [{ text }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 },
  metrics: { latencyMs: 5 },
});

const CONVERSE_STREAM_TEXT = (text: string) =>
  eventStream([
    ["messageStart", { role: "assistant" }],
    ["contentBlockDelta", { contentBlockIndex: 0, delta: { text } }],
    ["contentBlockStop", { contentBlockIndex: 0 }],
    ["messageStop", { stopReason: "end_turn" }],
    ["metadata", { usage: { inputTokens: 10, outputTokens: 3, totalTokens: 13 }, metrics: { latencyMs: 5 } }],
  ]);

const CHAT_COMPLETION = {
  id: "chatcmpl-bedrock-cc",
  object: "chat.completion",
  model: "global.openai.gpt-6.1-sol",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "call_0", type: "function", function: { name: "get_weather", arguments: "{}" } },
          { id: "call_1", type: "function", function: { name: "get_weather", arguments: "{\"day\":2}" } },
        ],
      },
      finish_reason: "tool_calls",
    },
  ],
  usage: { prompt_tokens: 9, completion_tokens: 4, total_tokens: 13 },
};

/** The default answer for each Bedrock operation the gateway calls. */
const defaultReply: Responder = (r) => {
  if (r.path.endsWith("/openai/v1/chat/completions")) {
    if (r.body.stream) {
      const frames = [
        { id: "chatcmpl-s", choices: [{ index: 0, delta: { role: "assistant", content: "Hi " } }] },
        { id: "chatcmpl-s", choices: [{ index: 0, delta: { content: "there" }, finish_reason: "stop" }] },
        { id: "chatcmpl-s", choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } },
      ];
      return {
        headers: { "content-type": "text/event-stream" },
        body: frames.map((f) => `data: ${JSON.stringify(f)}\n\n`).join("") + "data: [DONE]\n\n",
      };
    }
    return { body: CHAT_COMPLETION };
  }
  if (r.path.endsWith("/converse-stream")) {
    return {
      headers: { "content-type": "application/vnd.amazon.eventstream" },
      body: CONVERSE_STREAM_TEXT("streamed answer"),
    };
  }
  if (r.path.endsWith("/converse")) return { body: CONVERSE_TEXT("converse answer") };
  if (r.path.endsWith("/invoke")) {
    if (r.body.texts) {
      return { body: { id: "e1", response_type: "embeddings_by_type", embeddings: { float: [[0.1, 0.2], [0.3, 0.4]] }, meta: { billed_units: { input_tokens: 6 } } } };
    }
    return {
      body: {
        id: "msg_bdrk_1",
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
};

describe("Amazon Bedrock: Converse, Chat Completions and errors", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let etcdReachable = false;
  const received: Received[] = [];
  let respond: Responder = defaultReply;

  async function chat(body: Record<string, unknown>) {
    const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    return { status: res.status, text, requestId: res.headers.get("x-aibp-request-id") ?? "" };
  }

  /** The requests the upstream received while `run` was in flight. */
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
        const headers = { "content-type": "application/json", ...(reply.headers ?? {}) };
        res.writeHead(reply.status ?? 200, headers);
        res.end(
          typeof reply.body === "string" || Buffer.isBuffer(reply.body)
            ? reply.body
            : JSON.stringify(reply.body),
        );
      });
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const base = `http://127.0.0.1:${addr.port}`;

    // The access-log line the request-id case reads is an INFO line.
    app = await spawnApp({ extraEnv: { RUST_LOG: "info" } });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "bedrock-cc-e2e-pk",
      provider: "bedrock",
      adapter: "bedrock",
      secret: JSON.stringify({
        access_key_id: "AKIA-cc-e2e",
        secret_access_key: "sk-cc-e2e",
        region: "us-east-1",
      }),
      api_base: base,
    });
    const models: Array<[string, string]> = [
      ["cc-gpt", "global.openai.gpt-6.1-sol"],
      ["cc-gpt-bare", "openai.gpt-6-sol"],
      ["cc-grok", "us.xai.grok-4.6"],
      ["cc-grok-bare", "xai.grok-4.6"],
      ["cc-llama", "meta.llama3-3-70b-instruct-v1:0"],
      ["cc-gptoss", "openai.gpt-oss-120b-1:0"],
      ["cc-nova2", "us.amazon.nova-2-lite-v1:0"],
      ["cc-claude", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"],
      ["cc-arn-app", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123xyz"],
      [
        "cc-arn-claude",
        "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
      ],
      ["cc-cohere", "cohere.embed-v4:0"],
    ];
    for (const [alias, name] of models) {
      await seed.createModel({
        display_name: alias,
        provider: "bedrock",
        model_name: name,
        provider_key_id: pk.id,
      });
    }
    const azure = await seed.createProviderKey({
      display_name: "bedrock-cc-e2e-azure",
      provider: "azure-openai",
      adapter: "azure-openai",
      secret: "az-key",
      api_base: base,
    });
    await seed.createModel({
