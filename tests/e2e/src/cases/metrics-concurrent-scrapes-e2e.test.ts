import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { metricDelta, scrapeMetrics } from "../harness/metrics.js";

const MODEL = "concurrent-metrics";
const ESCAPED_MODELS = [String.raw`model\x`, String.raw`model\\x`];
const KEYS = Array.from({ length: 64 }, (_, i) => `sk-concurrent-metrics-${i}`);

function resources(base: string): string {
  return `
_format_version: "1"
provider_keys:
  - display_name: metrics-upstream
    provider: openai
    api_key: sk-mock
    api_base: ${base}/v1
models:
${[MODEL, ...ESCAPED_MODELS].map((model) => `  - display_name: ${JSON.stringify(model)}
    provider: openai
    model_name: mock-model
    provider_key: metrics-upstream`).join("\n")}
api_keys:
${KEYS.map((key, i) => `  - display_name: metrics-caller-${i}
    key_hash: ${createHash("sha256").update(key).digest("hex")}
    allowed_models: ${JSON.stringify([MODEL, ...ESCAPED_MODELS])}`).join("\n")}
`;
}

describe("concurrent and cancelled metric scrapes preserve request observations", () => {
  let app: SpawnedApp;
  let upstream: OpenAiUpstream;

  beforeAll(async () => {
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "metrics-response",
        object: "chat.completion",
        model: "mock-model",
        choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
        usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
      },
