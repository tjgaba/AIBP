import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the per-execution guardrail latency histogram
// `aibp_guardrail_latency_seconds` (AIBP-Cloud#1076). Every guardrail
// consulted on a request must record one observation labelled with the
// row name, kind, phase (input/output), enforced result, and — for
// fail-open bypasses — the bounded error tag. Covered results: allowed,
// blocked (local keyword, remote moderation, output hook), bypassed
// (moderation 5xx + fail_open), and monitor-mode would_block. The series
// must render as a real bucketed histogram (`_bucket{le=…}`), not a
// summary, so operators can compute P50/P95/P99.
//
// The aggregate block/bypass counters share that same execution chokepoint.
// A protocol matrix below pins their coverage across Chat Completions,
// Messages, and Responses; before this regression fix they were emitted by
// the Chat UsageEvent path alone.

const CALLER = "sk-guardrail-metrics-e2e-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const KW_BLOCK_MARKER = "kwblockmarker";
const KW_MONITOR_MARKER = "kwmonitormarker";
const OUTPUT_LEAK_MARKER = "outputleakmarker";
const RISKY_MARKER = "moderationriskymarker";
const ERROR_MARKER = "moderationfivehundredmarker";

const MODEL_CLEAN = "guardrail-metrics-clean";
const MODEL_LEAKY = "guardrail-metrics-leaky";
const MODEL_PROTOCOL_MATRIX = "guardrail-metrics-protocol-matrix";

interface ModerationMock {
  baseUrl: string;
  close(): Promise<void>;
}

/** Flags input containing RISKY_MARKER; 500s on ERROR_MARKER. */
async function startModerationMock(): Promise<ModerationMock> {
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let input = "";
      try {
        const body = JSON.parse(raw);
        input = typeof body.input === "string" ? body.input : "";
      } catch {
        // leave defaults
      }
      if (input.includes(ERROR_MARKER)) {
        res.statusCode = 500;
        res.end("mock moderation outage");
        return;
      }
      const risky = input.includes(RISKY_MARKER);
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          id: "modr-mock",
          model: "omni-moderation-latest",
          results: [
            {
              flagged: risky,
              categories: { violence: risky },
              category_scores: { violence: risky ? 0.97 : 0.01 },
            },
          ],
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
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

function chatCompletionBody(id: string, content: string) {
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
    usage: { prompt_tokens: 5, completion_tokens: 8, total_tokens: 13 },
  };
}

/**
 * Sum the `aibp_guardrail_latency_seconds_count` values of every series
 * matching all given label pairs (labels appear in arbitrary order in the
 * exposition). 0 when no series matches yet.
 */
function guardrailCount(scrape: string, labels: Record<string, string>): number {
  let sum = 0;
  for (const line of scrape.split("\n")) {
    if (!line.startsWith("aibp_guardrail_latency_seconds_count{")) continue;
    if (
      !Object.entries(labels).every(([k, v]) => line.includes(`${k}="${v}"`))
    ) {
      continue;
    }
    const v = parseFloat(line.split("}").at(-1)?.trim() ?? "");
    if (!Number.isNaN(v)) sum += v;
  }
  return sum;
}

function counterValue(
  scrape: string,
  series: string,
  labels: Record<string, string> = {},
): number {
  let sum = 0;
  for (const line of scrape.split("\n")) {
    if (line !== series && !line.startsWith(`${series}{`) && !line.startsWith(`${series} `)) {
      continue;
    }
    if (!Object.entries(labels).every(([k, v]) => line.includes(`${k}="${v}"`))) {
      continue;
    }
    const value = Number(line.trim().split(/\s+/).at(-1));
    if (!Number.isNaN(value)) sum += value;
  }
  return sum;
}

describe("guardrail latency metrics e2e: per-execution histogram", () => {
  let app: SpawnedApp | undefined;
  let cleanUpstream: OpenAiUpstream | undefined;
  let leakyUpstream: OpenAiUpstream | undefined;
  let moderation: ModerationMock | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
