import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// An ensemble emits one UsageEvent per panel member and judge, but its
// Prometheus families describe the caller-visible request. They therefore
// carry the panel+judge aggregate under the ensemble alias. Before this
// coverage test, both streaming and non-streaming ensemble requests silently
// emitted zero token metrics, and streaming omitted the detailed TTFT family.

const CALLER = "sk-ensemble-prometheus-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const NONSTREAM_MODEL = "prom-ensemble-nonstream";
const STREAM_MODEL = "prom-ensemble-stream";
const NONSTREAM_ESTIMATED_MODEL = "prom-ensemble-nonstream-estimated";
const STREAM_ESTIMATED_MODEL = "prom-ensemble-stream-estimated";
const NONSTREAM_FAILED_ESTIMATED_MODEL = "prom-ensemble-nonstream-failed-estimated";
const STREAM_FAILED_ESTIMATED_MODEL = "prom-ensemble-stream-failed-estimated";
const PANEL_MEMBER_QUOTA_MODEL = "prom-ensemble-panel-member-quota";
const JUDGE_MEMBER_QUOTA_MODEL = "prom-ensemble-judge-member-quota";
const NONSTREAM_FAILURE_CALLER = "sk-ensemble-failed-nonstream";
const STREAM_FAILURE_CALLER = "sk-ensemble-failed-stream";

const PANEL_USAGE = { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 };
const JUDGE_USAGE = { prompt_tokens: 7, completion_tokens: 11, total_tokens: 18 };
const AGGREGATE = { input: 11, output: 17, total: 28 };

function chatBody(id: string, content: string, usage?: typeof PANEL_USAGE) {
  return {
    id,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "gpt-4o-mini",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    ...(usage ? { usage } : {}),
  };
}

function streamEvents() {
  return [
    JSON.stringify({
      id: "chatcmpl-prom-ensemble-stream",
      object: "chat.completion.chunk",
      model: "gpt-4o-mini",
      choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
    }),
    JSON.stringify({
      id: "chatcmpl-prom-ensemble-stream",
      object: "chat.completion.chunk",
      model: "gpt-4o-mini",
      choices: [{ index: 0, delta: { content: "streamed synthesis" }, finish_reason: null }],
    }),
    JSON.stringify({
      id: "chatcmpl-prom-ensemble-stream",
      object: "chat.completion.chunk",
      model: "gpt-4o-mini",
      choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
      usage: JUDGE_USAGE,
    }),
    "[DONE]",
  ];
}

function metricValue(
  scrape: string,
  series: string,
  labels: Record<string, string>,
): number {
  return scrape
    .split("\n")
    .filter(
      (line) =>
        line.startsWith(`${series}{`) &&
        Object.entries(labels).every(([key, value]) => line.includes(`${key}="${value}"`)),
    )
    .map((line) => Number(line.trim().split(/\s+/).at(-1)))
    .filter((value) => !Number.isNaN(value))
    .reduce((sum, value) => sum + value, 0);
}

describe("ensemble Prometheus token and TTFT coverage", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    const panelA = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-panel-a", "panel answer A", PANEL_USAGE),
    });
    const panelB = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-panel-b", "panel answer B", PANEL_USAGE),
    });
    const judgeNonstream = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-judge-ns", "buffered synthesis", JUDGE_USAGE),
    });
    const judgeStream = await startOpenAiUpstream({
      streamEvents: streamEvents(),
      firstEventDelayMs: 25,
    });
    const panelNoUsageA = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-panel-est-a", "estimated panel answer A"),
    });
    const panelNoUsageB = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-panel-est-b", "estimated panel answer B"),
    });
    const judgeNoUsage = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-judge-est", "estimated buffered synthesis"),
    });
    const judgeFailure = await startOpenAiUpstream({
      status: 500,
      errorBody: { error: { message: "judge unavailable", type: "server_error" } },
    });
    const panelFailure = await startOpenAiUpstream({
      status: 500,
      errorBody: { error: { message: "panel unavailable", type: "server_error" } },
    });
    const quotaPanel = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-panel-quota", "estimated quota panel answer"),
    });
    const quotaJudge = await startOpenAiUpstream({
      nonStreamBody: chatBody("chatcmpl-judge-quota", "estimated quota synthesis"),
    });
    upstreams.push(
      panelA,
      panelB,
      judgeNonstream,
      judgeStream,
      panelNoUsageA,
      panelNoUsageB,
      judgeNoUsage,
      judgeFailure,
      panelFailure,
      quotaPanel,
      quotaJudge,
    );

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const seedDirect = async (
      displayName: string,
      upstream: OpenAiUpstream,
      extra: Record<string, unknown> = {},
    ) => {
      const pk = await seed.createProviderKey({
        display_name: `${displayName}-pk`,
        secret: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: displayName,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
        ...extra,
      });
    };
    await seedDirect("prom-ensemble-panel-a", panelA);
    await seedDirect("prom-ensemble-panel-b", panelB);
    await seedDirect("prom-ensemble-judge-ns", judgeNonstream);
    await seedDirect("prom-ensemble-judge-stream", judgeStream);
    await seedDirect("prom-ensemble-panel-est-a", panelNoUsageA);
    await seedDirect("prom-ensemble-panel-est-b", panelNoUsageB);
    await seedDirect("prom-ensemble-judge-est", judgeNoUsage);
    await seedDirect("prom-ensemble-judge-fail", judgeFailure);
    await seedDirect("prom-ensemble-panel-fail", panelFailure);
    await seedDirect("prom-ensemble-panel-quota", quotaPanel, {
