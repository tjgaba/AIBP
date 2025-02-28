import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import {
  awaitWindowHeadroom,
  EtcdClient,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  startMcpUpstream,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type A2aUpstream,
  type McpUpstream,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a request the gateway refuses itself files a terminal usage event
// whose `error_message` names the failure with the access log's text — on
// every endpoint, through one shared helper — for the failures whose text
// is entirely the gateway's own. A failure that can quote what the caller
// sent (`invalid_request_error`) keeps the message empty.
//
// Before, those events carried `error_class` alone, so the control plane's
// usage log and the OTLP span showed a semantic router's failed decision,
// an unknown model or a guardrail block with no reason at all.

const CALLER = "sk-gateway-error-message-caller";
const LIMITED = "sk-gateway-error-message-limited";
const LIMITED_A2A = "sk-gateway-error-message-limited-a2a";
const LIMITED_MCP = "sk-gateway-error-message-limited-mcp";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

/** One field of an access-log line, as the text formatter writes it. */
function field(line: string, name: string): string | undefined {
  const m = new RegExp(`(?:^|\\s)${name}=("(?:[^"\\\\]|\\\\.)*"|\\S+)`).exec(line);
  if (!m) return undefined;
  return m[1].startsWith('"') ? (JSON.parse(m[1]) as string) : m[1];
}

const SLS_PROJECT = "gem-project";
const LOGSTORE = "gem-logstore";
const CREDENTIAL_REF = "gem";
const FORBIDDEN = "gemforbiddenword";

const chatChunk = (delta: Record<string, unknown>, finish: string | null = null) =>
  JSON.stringify({
    id: "chatcmpl-gem-stream",
    object: "chat.completion.chunk",
    created: 1,
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
// A streamed answer the output guardrail refuses once it has read it all.
const LEAKY_STREAM = [
  chatChunk({ role: "assistant" }),
  chatChunk({ content: "here is " }),
  chatChunk({ content: FORBIDDEN }),
  chatChunk({}, "stop"),
  "[DONE]",
];
const sse = (event: string, data: Record<string, unknown>) =>
  `event: ${event}\ndata: ${JSON.stringify({ type: event, ...data })}\n\n`;
// The same answer on Anthropic's own stream wire.
const LEAKY_ANTHROPIC_STREAM = [
  sse("message_start", {
    message: {
      id: "msg_gem",
      type: "message",
      role: "assistant",
      model: "claude-sonnet-4-5",
      content: [],
      stop_reason: null,
      usage: { input_tokens: 3, output_tokens: 1 },
    },
  }),
  sse("content_block_start", { index: 0, content_block: { type: "text", text: "" } }),
  sse("content_block_delta", { index: 0, delta: { type: "text_delta", text: `here is ${FORBIDDEN}` } }),
  sse("content_block_stop", { index: 0 }),
  sse("message_delta", { delta: { stop_reason: "end_turn" }, usage: { output_tokens: 3 } }),
  sse("message_stop", {}),
];
/** A realtime upstream that answers every client frame with `response.done`. */
async function startRealtimeUpstream(): Promise<{ port: number; close(): Promise<void> }> {
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.on("message", () => {
      socket.send(JSON.stringify({ type: "response.done", response: { usage: {} } }));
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

const STREAM_REFUSAL = "response blocked by content policy (guardrail 'gem-output-block')";

describe("gateway-side failures name themselves on the usage event", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let upstream: OpenAiUpstream | undefined;
  let leaky: OpenAiUpstream | undefined;
  let leakyResponses: OpenAiUpstream | undefined;
  let leakyStream: OpenAiUpstream | undefined;
  let leakyCompletions: OpenAiUpstream | undefined;
  let leakyTranscript: OpenAiUpstream | undefined;
  let leakyAnthropic: OpenAiUpstream | undefined;
  let agent: A2aUpstream | undefined;
  let mcp: McpUpstream | undefined;
  let realtime: { port: number; close(): Promise<void> } | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    upstream = await startOpenAiUpstream();
    // Answers every route with text the output guardrail refuses.
    leaky = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-leaky",
        object: "chat.completion",
        created: 1,
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: `here is ${FORBIDDEN}` },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 3, completion_tokens: 3, total_tokens: 6 },
      },
    });

    leakyResponses = await startOpenAiUpstream({
      nonStreamBody: {
        id: "resp_leaky",
        object: "response",
        status: "completed",
        model: "gpt-4o-mini",
        output: [
          {
            type: "message",
            role: "assistant",
            content: [{ type: "output_text", text: `here is ${FORBIDDEN}` }],
          },
        ],
        usage: { input_tokens: 3, output_tokens: 3, total_tokens: 6 },
      },
    });

    leakyStream = await startOpenAiUpstream({ streamEvents: LEAKY_STREAM });
    leakyCompletions = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-leaky",
        object: "text_completion",
        created: 1,
        model: "gpt-3.5-turbo-instruct",
        choices: [{ index: 0, text: `here is ${FORBIDDEN}`, finish_reason: "stop" }],
        usage: { prompt_tokens: 3, completion_tokens: 3, total_tokens: 6 },
      },
    });
    leakyTranscript = await startOpenAiUpstream({
      nonStreamBody: { text: `here is ${FORBIDDEN}` },
    });
    leakyAnthropic = await startOpenAiUpstream({ rawStreamFrames: LEAKY_ANTHROPIC_STREAM });
    agent = await startA2aUpstream({ cardMount: "origin" });
    mcp = await startMcpUpstream("gemmcp");
    realtime = await startRealtimeUpstream();

    app = await spawnApp({
      logLevel: "info",
      extraEnv: {
