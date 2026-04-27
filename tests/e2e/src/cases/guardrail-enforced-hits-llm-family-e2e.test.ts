import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  pickFreePort,
  ProxyClient,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  waitForToken,
  type A2aUpstream,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `UsageEvent.guardrail_enforced_hits` across the LLM handler family
// (api7/aibp#1024), against a real DP + etcd + a real SOC export target.
//
// AIBP-Cloud#1330 shipped the audit chain on `/mcp` only. The gap on the
// rest of the family was SILENT: an ENFORCING mask on `/v1/messages` or
// `/v1/responses` showed up in Prometheus and rewrote the response, while
// the /logs row for that same request looked exactly like "no guardrail
// acted". `/v1/messages` carries Claude-Code traffic and `/v1/responses`
// carries Codex traffic, so a chat-only test would have stayed green
// forever while the two families that matter misbehaved — which is why
// both are driven here by hand, streaming and not.
//
// One PII row governs every LLM endpoint. Each endpoint gets its OWN detector
// inside that row, matching a marker only that endpoint's upstream emits, so
// the exported entry's `counts` key says which handler produced it — no
// ordering assumptions, no cross-talk between cases. A dedicated keyword row
// covers the A2A block path, whose terminal event has no LLM usage envelope.
//
// Pinned contract, per endpoint:
//   - the exported usage event carries an enforced-hit entry naming the
//     configured ROW (not the detector, not the kind), the hook it fired
//     on, and `action: "masked"`;
//   - the per-detector count is the endpoint's own detector;
//   - the masked VALUE never reaches the SOC target (#153 no-leak).

const KEY = "sk-enforced-hits-llm-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "enforced-hits-llm";

const ROW = "llm-family-mask";
const A2A_ROW = "a2a-input-block";
const A2A_MARKER = "a2ablock-7f3a06";

/** Per-endpoint marker + the detector name that masks it. */
const CASES = {
  chat: { marker: "chatmark-7f3a01", detector: "chat_marker" },
  chatStream: { marker: "streammark-7f3a02", detector: "chat_stream_marker" },
  messages: { marker: "msgmark-7f3a03", detector: "messages_marker" },
  responses: { marker: "respmark-7f3a04", detector: "responses_marker" },
  rerank: { marker: "rerankmark-7f3a05", detector: "rerank_marker" },
  completions501: {
    marker: "completion501-7f3a07",
    detector: "completion_501_marker",
  },
  embeddings501: {
    marker: "embedding501-7f3a08",
    detector: "embedding_501_marker",
  },
  images501: { marker: "image501-7f3a09", detector: "image_501_marker" },
} as const;

interface EnforcedHit {
  guardrail_name: string;
  hook: string;
  action: string;
  error_type?: string;
  counts?: Record<string, number>;
  duration_us?: number;
}

/**
 * Pull every `guardrail_enforced_hits` array the exporter rendered.
 *
 * The SLS encoder writes each field with `serde_json::to_value`, whose
 * objects are BTreeMap-ordered, so an entry's first key is `action` rather
 * than the struct's declaration order. Both spellings are accepted so a
 * later encoder change does not silently turn this into a no-op match.
 *
 * `guardrail_monitor_hits` renders with the same leading keys, so its
 * entries are dropped by their `would_*` actions — otherwise adding a
 * monitor-mode member to one of these rows would make the per-endpoint
 * assertions below compare a staged hit against an enforced contract.
 */
const hitsIn = (decoded: string): EnforcedHit[] =>
  [...decoded.matchAll(/\[\{"(?:action|guardrail_name)":.*?\}\]/g)]
    .map((m) => {
      try {
        return JSON.parse(m[0]) as EnforcedHit[];
      } catch {
        return null;
      }
    })
    .filter((a): a is EnforcedHit[] => Array.isArray(a))
    .flat()
    .filter((h) => !h.action?.startsWith("would_"));

describe("guardrail enforced hits on the LLM handler family", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let a2aUpstream: A2aUpstream | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // One upstream per endpoint: the mock serves a single canned reply on
    // every path, and the four endpoints need four different wire shapes
    // (plus one of them streams). Separate servers keep the cases
    // independent of the order vitest runs them in.
    const chatUp = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-enforced-1",
        object: "chat.completion",
        model: "gpt-4o-2024-08-06",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: `build ${CASES.chat.marker} done` },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 4, total_tokens: 9 },
      },
    });
    const chatStreamUp = await startOpenAiUpstream({
      streamEvents: [
        JSON.stringify({
          id: "cmpl-enforced-2",
          model: "gpt-4o-2024-08-06",
          choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
        }),
        JSON.stringify({
          id: "cmpl-enforced-2",
          model: "gpt-4o-2024-08-06",
          choices: [
            {
              index: 0,
              delta: { content: `build ${CASES.chatStream.marker} done` },
              finish_reason: null,
            },
          ],
        }),
        JSON.stringify({
          id: "cmpl-enforced-2",
          model: "gpt-4o-2024-08-06",
          choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
        }),
        "[DONE]",
      ],
      eventDelayMs: 2,
    });
    const messagesUp = await startOpenAiUpstream({
      nonStreamBody: {
        id: "msg_enforced_3",
        type: "message",
        role: "assistant",
        content: [{ type: "text", text: `build ${CASES.messages.marker} done` }],
        model: "claude-3-5-haiku-20241022",
        stop_reason: "end_turn",
        usage: { input_tokens: 6, output_tokens: 4 },
      },
    });
    const responsesUp = await startOpenAiUpstream({
      nonStreamBody: {
        id: "resp-enforced-4",
        object: "response",
        model: "gpt-4o-2024-08-06",
        output: [
          {
            type: "message",
            id: "msg-1",
            role: "assistant",
            content: [{ type: "output_text", text: `build ${CASES.responses.marker} done` }],
          },
        ],
        usage: { input_tokens: 6, output_tokens: 4, total_tokens: 10 },
      },
    });
    // Deliberately no usage object: /v1/rerank historically dropped the
    // entire event here, including a mask that already happened on input.
    const rerankUp = await startOpenAiUpstream({
      nonStreamBody: {
        id: "rerank-enforced-5",
        results: [],
      },
    });
    upstreams.push(chatUp, chatStreamUp, messagesUp, responsesUp, rerankUp);
    a2aUpstream = await startA2aUpstream({ wireShape: "0.3" });

    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });

    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-enforced-hits",
