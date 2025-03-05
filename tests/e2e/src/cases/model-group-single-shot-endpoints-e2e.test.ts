import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type CapturedSpan, type MockOtlp } from "../harness/otlp-mock.js";

// E2E for AIBP-Cloud#1111: a Model Group addressed on /v1/completions
// answered 400 "routing models can't be dispatched directly" — the handler
// dispatched the group itself instead of walking its targets the way
// /v1/chat/completions and /v1/messages do. The same gap sat on every
// other single-shot endpoint, so each one is driven here through a
// two-target failover group whose FIRST target is a failing upstream: a
// 200 served by the second target proves the group was resolved AND that
// it failed over.
//
// The same failover is then read back through telemetry (#655): one usage
// event per upstream attempt — a failed, unbilled `initial` on the first
// target and a `fallback` on the second — plus the per-attempt deployment
// and fallback counters, exactly as /v1/chat/completions reports a
// failover. The usage events are observed through the per-env OTLP
// fan-out, which exports one span per event. The request's one access-log
// line carries the same failover as its routing summary.
//
// Each endpoint also serves a `least_latency` group whose slower target is
// declared first: once both targets have answered once, the faster one
// must serve, which it can only do if the endpoint feeds the per-target
// latency the strategy ranks by.
//
// Last, each endpoint serves a `least_busy` group whose slow target is
// declared first: while one request is still in flight on it, the next
// must go to the idle target, which it can only do if the endpoint counts
// its requests in flight. The two relayed bodies — synthesized speech and
// a streamed transcript — must keep the target counted until the relay
// ends, not only until the response head is out.

const CALLER_PLAINTEXT = "sk-model-group-single-shot-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

// One body every single-shot endpoint's response parser accepts, so a
// single healthy upstream can serve the whole family.
const OK_BODY = {
  id: "video_ok_1",
  object: "video",
  status: "queued",
  progress: 0,
  created: 1,
  created_at: 1,
  model: "upstream-echo",
  text: "served-by-ok-target",
  choices: [{ index: 0, text: "served-by-ok-target", finish_reason: "stop" }],
  data: [
    { object: "embedding", index: 0, embedding: [0.1, 0.2], url: "https://example.com/i.png" },
  ],
  results: [{ index: 0, relevance_score: 0.9 }],
  usage: {
    prompt_tokens: 3,
    completion_tokens: 2,
    total_tokens: 5,
    input_tokens: 3,
    output_tokens: 2,
  },
};

const OK_UPSTREAM_MODEL = "ok-target-upstream";

/** One `key=value` field of an access-log line. */
function field(line: string, name: string): string | undefined {
  const m = line.match(new RegExp(`\\b${name}=(?:"([^"]*)"|([^\\s]+))`));
  if (!m) return undefined;
  return m[1] ?? m[2];
}

type Call = () => Promise<Response>;

/** The spans carrying one request's usage events, in attempt order. */
async function attemptSpans(otlp: MockOtlp, requestId: string, count: number): Promise<CapturedSpan[]> {
  // Attempt carriers only: the export also ships the trace's structural
  // SERVER / logical spans, which share the request id but no attempt.
  const matching = () =>
    otlp.spans
      .filter(
        (s) =>
          s.attributes["aibp.request_id"] === requestId && s.attributes["aibp.attempt_index"] !== undefined,
      )
      .sort((a, b) => Number(a.attributes["aibp.attempt_index"]) - Number(b.attributes["aibp.attempt_index"]));
  const deadline = Date.now() + 10_000;
  while (Date.now() < deadline) {
    if (matching().length >= count) break;
    await new Promise((r) => setTimeout(r, 50));
  }
  // Settle past the count: a surplus event would arrive in the same export.
  await new Promise((r) => setTimeout(r, 300));
  return matching();
}

describe("Model Group dispatch on the single-shot endpoints (AIBP-Cloud#1111)", () => {
  let app: SpawnedApp | undefined;
  let etcdReachable = false;
  let bad: OpenAiUpstream | undefined;
  let ok: OpenAiUpstream | undefined;
  let slow: OpenAiUpstream | undefined;
  let fast: OpenAiUpstream | undefined;
  let busySlow: OpenAiUpstream | undefined;
  let busySpeech: OpenAiUpstream | undefined;
  let busyTranscript: OpenAiUpstream | undefined;
  let otlp: MockOtlp | undefined;
  const auth = { authorization: `Bearer ${CALLER_PLAINTEXT}` };

  const json = (path: string, body: Record<string, unknown>): Call => () =>
    fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: { ...auth, "content-type": "application/json" },
      body: JSON.stringify(body),
    });

  const multipart = (path: string, fields: Record<string, string>, file: string): Call => () => {
    const form = new FormData();
    for (const [k, v] of Object.entries(fields)) form.set(k, v);
    form.set(file, new Blob([new Uint8Array([0x49, 0x44, 0x33])], { type: "application/octet-stream" }), "f.bin");
    return fetch(`${app!.proxyUrl}${path}`, { method: "POST", headers: auth, body: form });
  };

  // [label, group name, upstream path the gateway calls, the call]. The
  // call takes the model to address, so the least-latency groups below
  // drive the same requests.
  const endpoints: Array<[string, string, string, (model: string) => Call]> = [
    ["completions", "grp-completions", "/v1/completions", (m) => json("/v1/completions", { model: m, prompt: "hi" })],
    ["embeddings", "grp-embeddings", "/v1/embeddings", (m) => json("/v1/embeddings", { model: m, input: "hi" })],
    [
      "rerank",
      "grp-rerank",
      "/v1/rerank",
      (m) => json("/v1/rerank", { model: m, query: "q", documents: ["a", "b"] }),
    ],
    [
      "images/generations",
      "grp-images",
      "/v1/images/generations",
      (m) => json("/v1/images/generations", { model: m, prompt: "a cat" }),
    ],
    [
      "images/edits",
      "grp-images-edits",
      "/v1/images/edits",
      (m) => multipart("/v1/images/edits", { model: m, prompt: "a hat" }, "image"),
    ],
    [
      "audio/transcriptions",
      "grp-transcriptions",
      "/v1/audio/transcriptions",
      (m) => multipart("/v1/audio/transcriptions", { model: m }, "file"),
    ],
    [
      "audio/translations",
      "grp-translations",
      "/v1/audio/translations",
      (m) => multipart("/v1/audio/translations", { model: m }, "file"),
    ],
    [
      "audio/speech",
      "grp-speech",
