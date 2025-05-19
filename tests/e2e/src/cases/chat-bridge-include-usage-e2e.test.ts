import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a streamed /v1/chat/completions request with the OpenAI SDK's
// `stream_options: {include_usage: true}`, sent to a model whose upstream
// speaks another protocol.
//
// `stream_options` is an OpenAI request parameter. The Anthropic Messages API
// (and Claude on Vertex AI) refuses any top-level field it does not define, so
// it must not reach those upstreams — the request is answered, not refused.
//
// `include_usage` itself is a promise about the response the caller reads:
// one extra chunk, after the finish chunk, whose `choices` is empty and which
// alone carries `usage`. Claude reports usage on the same event that ends the
// message, and Gemini on its last chunk beside the finish reason, so the usage
// has to arrive on a chunk of its own all the same — and once, even when
// the upstream reports running counts on earlier frames too.
//
// Without `include_usage` no chunk carries usage at all, whichever upstream
// served the stream — including an OpenAI-compatible one that reports usage on
// its finish chunk — while the usage event still records what was reported.
//
// The mock upstream accepts only the top-level fields the Messages API
// documents and rejects anything else the way Anthropic does.

const CALLER = "sk-chat-bridge-include-usage";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const LOGSTORE = "chat-bridge-include-usage-store";

const MODELS = {
  anthropic: "include-usage-anthropic",
  vertexClaude: "include-usage-vertex-claude",
  vertexGemini: "include-usage-vertex-gemini",
  // An OpenAI-compatible upstream (Mistral, vLLM, …) that puts the usage on
  // its finish chunk rather than on a chunk of its own.
  openaiCompat: "include-usage-openai-compat",
} as const;

const ANTHROPIC_FIELDS = new Set([
  "model",
  "messages",
  "max_tokens",
  "system",
  "metadata",
  "stop_sequences",
  "stream",
  "temperature",
  "top_k",
  "top_p",
  "tools",
  "tool_choice",
  "thinking",
  "service_tier",
  "container",
  "mcp_servers",
  "context_management",
  "output_config",
  "inference_geo",
  "cache_control",
]);
// Claude on Vertex AI takes the version in the body and the model in the URL.
const VERTEX_CLAUDE_FIELDS = new Set([...ANTHROPIC_FIELDS, "anthropic_version"]);

function anthropicStream(): string {
  return [
    {
      type: "message_start",
      message: {
        id: "msg_include_usage",
        type: "message",
        role: "assistant",
        content: [],
        model: "claude-sonnet-4-5",
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 21, output_tokens: 1 },
      },
    },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Paris." } },
    { type: "content_block_stop", index: 0 },
    { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 5 } },
    { type: "message_stop" },
