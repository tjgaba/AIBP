import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the access-log line reports how many request-body bytes the gateway
// read and how many response-body bytes it handed to the server. Every
// expected value below is what THIS client sent or received, byte for
// byte: SSE framing and keep-alive heartbeats are bytes the client
// receives, so they are in the count; a request refused before its body
// was read, or a response whose head was never written, has no size to
// report and must say nothing rather than `0`.

const KEY = "sk-access-log-body-bytes";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const BODY_LIMIT = 4096;
const HEARTBEAT_INTERVAL_S = 1;
const SPEECH_CHUNKS = ["ID3", "audio-part-1", "audio-part-2", "audio-part-3"];
const SPEECH_CHUNK_DELAY_MS = 300;

const chatChunk = (content: string) =>
  JSON.stringify({
    id: "c-bytes",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { content }, finish_reason: null }],
  });
const chatFinish = () =>
  JSON.stringify({
    id: "c-bytes",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  });
const CHAT_COMPLETION = {
  id: "chatcmpl-bytes",
  object: "chat.completion",
  model: "gpt-4o-mini",
  choices: [{ index: 0, message: { role: "assistant", content: "hello there" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};

const MESSAGES_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_bytes",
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
  JSON.stringify({ type: "response.created", response: { id: "resp-bytes", model: "gpt-4o-mini" } }),
  JSON.stringify({ type: "response.output_text.delta", delta: "hi" }),
  JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp-bytes",
      status: "completed",
      model: "gpt-4o-mini",
      usage: { input_tokens: 3, output_tokens: 1, total_tokens: 4 },
    },
  }),
  "[DONE]",
];

/** The value of an unsigned-integer field on the line, or `undefined`. */
function numField(line: string, name: string): number | undefined {
  const m = line.match(new RegExp(`(?:^| )${name}=(\\d+)(?: |$)`));
  return m ? Number(m[1]) : undefined;
}

describe("the access log reports request and response body sizes", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let etcdReachable = false;

  const up = async (opts: Parameters<typeof startOpenAiUpstream>[0]) => {
    const u = await startOpenAiUpstream(opts);
    upstreams.push(u);
    return u;
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    const chatUp = await up({ nonStreamBody: CHAT_COMPLETION });
    // Silent long enough for at least two heartbeats before the first frame.
    const slowUp = await up({ firstEventDelayMs: 2_500, streamEvents: [chatChunk("late"), chatFinish(), "[DONE]"] });
