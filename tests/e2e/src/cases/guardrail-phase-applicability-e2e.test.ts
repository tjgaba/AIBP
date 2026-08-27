import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a guardrail leaves an `aibp_guardrail_latency_seconds` sample only
// on the hook it is attached to. An input-only row has no `phase="output"`
// series, an output-only row no `phase="input"` one, and a `both` row has
// both — on non-streaming and streaming requests, across the chat,
// messages and responses surfaces. A row that does not apply at a phase
// did no work there, so a zero-length `allowed` sample on that phase would
// inflate its per-phase counts and drag its latency distribution to zero.

const CALLER = "sk-guardrail-phase-applicability-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");
const MODEL = "guardrail-phase-applicability";
const MODEL_STREAM = "guardrail-phase-applicability-stream";

const IN_KW = "phase-kw-input-only";
const OUT_KW = "phase-kw-output-only";
const BOTH_KW = "phase-kw-both";
const IN_MOD = "phase-moderation-input-only";

async function startModerationMock(): Promise<{ baseUrl: string; close(): Promise<void> }> {
  const server: Server = createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          id: "modr-mock",
          model: "omni-moderation-latest",
          results: [{ flagged: false, categories: {}, category_scores: {} }],
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", resolve);
  });
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve())),
      ),
  };
}

function chunk(delta: Record<string, unknown>, extra: Record<string, unknown> = {}): string {
  return JSON.stringify({
    id: "chatcmpl-phase",
    object: "chat.completion.chunk",
    model: "deepseek-chat",
    choices: [{ index: 0, delta, ...extra }],
  });
}

/** `aibp_guardrail_latency_seconds_count` summed over series matching every label. */
function latencyCount(scrape: string, labels: Record<string, string>): number {
  let sum = 0;
  for (const line of scrape.split("\n")) {
    if (!line.startsWith("aibp_guardrail_latency_seconds_count{")) continue;
    if (!Object.entries(labels).every(([k, v]) => line.includes(`${k}="${v}"`))) continue;
    const v = Number(line.split("}").at(-1)?.trim());
    if (!Number.isNaN(v)) sum += v;
  }
  return sum;
}

describe("guardrail phase applicability e2e: samples only on attached hooks", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let moderation: Awaited<ReturnType<typeof startModerationMock>> | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
