import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: /v1/chat/completions STREAMING against an Anthropic-provider model
// records prompt (input) tokens (#450, finding #1).
//
// This is the bridge `chat_stream` path (OpenAI-compatible chat → Anthropic
// upstream), distinct from the /v1/messages passthrough fixed in #245.
// Pre-fix, `AnthropicStreamStartMessage` dropped `usage.input_tokens` from
// the `message_start` event, so prompt tokens were recorded as 0 for the
// whole stream — silently under-counting TPM/budget/telemetry on every
// Anthropic (and Vertex Claude) streaming chat request.
//
// We drive a real streaming request through the DP binary against a mock
// Anthropic streaming upstream, then scrape /metrics and assert the per-
// request input-token counter is non-zero.

const CALLER = "sk-chat-anth-stream-input";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const INPUT_TOKENS = 41;
const OUTPUT_TOKENS = 58;
const STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_chat_450",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: INPUT_TOKENS, output_tokens: 1 },
    },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "hi there" } }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: OUTPUT_TOKENS } }),
  JSON.stringify({ type: "message_stop" }),
];

describe("/v1/chat/completions anthropic streaming input tokens (#450)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream({ streamEvents: STREAM_EVENTS, eventDelayMs: 2 });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "chat-anth-stream-pk",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-anth-mock",
      api_base: upstream.baseUrl,
