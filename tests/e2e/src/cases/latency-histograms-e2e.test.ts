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

// AIBP-Cloud#1011: TTFT and end-to-end request latency must be exposed
// as REAL Prometheus histograms — `_bucket{le=…}` series that
// `histogram_quantile()` can aggregate across DP instances — with a
// dedicated low-cardinality label set (env_id / endpoint / model /
// provider / status_class / streaming). The pre-existing duration series
// render as summaries (client-side quantiles), which cannot be
// re-aggregated; they stay untouched.
//
// Drives a real `aibp` + etcd + mock upstream through non-streaming,
// streaming, and failing chat requests plus a /v1/messages request, then
// scrapes the dedicated metrics listener. Exactly-once accounting is
// pinned via _count (a double-observation or dropped-observation
// regression shifts the count off 1).

const CALLER_PLAINTEXT = "sk-latency-histo-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const E2E_SERIES = "aibp_request_e2e_latency_seconds";
const TTFT_SERIES = "aibp_request_ttft_seconds";
const DETAILED_TTFT_SERIES = "aibp_llm_time_to_first_token_seconds";
const SIDES = ["upstream", "downstream"] as const;

const RESPONSES_NATIVE_MODEL = "histo-responses-native";
const RESPONSES_BRIDGE_MODEL = "histo-responses-bridge";

describe("latency histograms e2e: bucketed TTFT + e2e latency (#1011)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let responsesNativeUpstream: OpenAiUpstream | undefined;
  let responsesBridgeUpstream: OpenAiUpstream | undefined;
  let failUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-histo",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "quick reply" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 },
      },
    });
    // The mock serves SSE whenever streamEvents is set, so streaming
    // traffic gets its own upstream + model.
    streamUpstream = await startOpenAiUpstream({
      streamEvents: [
        '{"id":"strm-histo","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
        '{"id":"strm-histo","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"streamed text"},"finish_reason":null}]}',
        '{"id":"strm-histo","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        "[DONE]",
      ],
      eventDelayMs: 20,
    });
    responsesNativeUpstream = await startOpenAiUpstream({
      streamEvents: [
        JSON.stringify({
          type: "response.created",
          response: { id: "resp-histo-native", model: "gpt-4o-mini" },
        }),
        JSON.stringify({ type: "response.output_text.delta", delta: "native reply" }),
        JSON.stringify({
          type: "response.completed",
          response: {
            id: "resp-histo-native",
            status: "completed",
            model: "gpt-4o-mini",
            usage: { input_tokens: 7, output_tokens: 3, total_tokens: 10 },
          },
        }),
        "[DONE]",
      ],
      firstEventDelayMs: 25,
    });
    responsesBridgeUpstream = await startOpenAiUpstream({
      streamEvents: [
        JSON.stringify({
          id: "chatcmpl-histo-bridge",
          object: "chat.completion.chunk",
          model: "deepseek-chat",
          choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
        }),
        JSON.stringify({
          id: "chatcmpl-histo-bridge",
          object: "chat.completion.chunk",
          model: "deepseek-chat",
          choices: [{ index: 0, delta: { content: "bridged reply" }, finish_reason: null }],
        }),
        JSON.stringify({
          id: "chatcmpl-histo-bridge",
          object: "chat.completion.chunk",
          model: "deepseek-chat",
          choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
          usage: { prompt_tokens: 11, completion_tokens: 5, total_tokens: 16 },
        }),
        "[DONE]",
      ],
      firstEventDelayMs: 25,
    });
    failUpstream = await startOpenAiUpstream({
