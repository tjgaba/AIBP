import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, spawnApp, startOpenAiUpstream,
  waitConfigPropagation, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";
import { metricDelta, scrapeMetrics, sumMetric } from "../harness/metrics.js";

const KEY = "sk-metric-label-selection";
const TTFT = "aibp_request_ttft_seconds";
const E2E = "aibp_request_e2e_latency_seconds";
const contexts = [
  { endpoint: "chat/completions", provider: "openai", wire: "chat" },
  { endpoint: "messages", provider: "deepseek", wire: "chat" },
  { endpoint: "responses", provider: "deepseek", wire: "chat" },
  { endpoint: "messages", provider: "anthropic", wire: "anthropic" },
  { endpoint: "responses", provider: "openai", wire: "responses" },
];
const usage = { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 };
const streams: Record<string, unknown[]> = {
  chat: [
    { id: "labels", model: "upstream", choices: [{ index: 0, delta: { content: "ok" }, finish_reason: null }] },
    { id: "labels", model: "upstream", choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage },
  ],
  responses: [
    { type: "response.created", response: { id: "resp-labels", model: "upstream", status: "in_progress" } },
    { type: "response.completed", response: { id: "resp-labels", model: "upstream", status: "completed", output: [], usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 } } },
  ],
  anthropic: [
    { type: "message_start", message: { id: "msg-labels", model: "upstream", type: "message", role: "assistant", content: [], usage: { input_tokens: 10, output_tokens: 0 } } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "ok" } },
    { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 5 } },
    { type: "message_stop" },
  ],
};

describe("metric label configuration is applied to real request observations", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  const scenarios: Array<{ endpoint: string; model: string; name: string }> = [];
  let reachable = false;

  beforeAll(async () => {
