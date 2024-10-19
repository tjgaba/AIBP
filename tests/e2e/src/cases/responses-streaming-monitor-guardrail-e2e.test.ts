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

// E2E regression for AIBP-Cloud#1010: a MONITOR-mode output guardrail must
// never make a streaming /v1/responses request fail closed on the hold-back
// buffer cap.
//
// Pre-fix, ANY output-hook guardrail — enforcement_mode ignored — forced the
// streaming /v1/responses path into the whole-response hold-back branch with
// a 256 KiB cap, and an oversized stream was rejected 422 `content_filter`.
// A monitor rule ("observe, never block") therefore intermittently blocked
// exactly the long generations Codex produces: the customer-visible shape
// was 422 + 0 tokens + tens of seconds of latency on /v1/responses, while
// short responses passed — "monitor mode is flaky".
//
// The test is self-gating against config-propagation races:
//   1. block mode: the oversized stream 422s (proves the rule is loaded AND
//      pins the block-mode fail-closed secure default, which must not
//      change);
//   2. flip the SAME rule to monitor: the same oversized stream returns 200
//      with the full SSE released live — the block→monitor transition can
//      only mean monitor semantics took effect.

const CALLER_PLAINTEXT = "sk-issue-1010-monitor-stream";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FORBIDDEN_WORD = "BLOCKME";

// > 256 KiB (262 144 bytes) of SSE once the mock wraps each event in
// `data: ...\n\n`: 220 deltas × ~1.3 KB ≈ 295 KB. One delta carries the
// forbidden literal so the monitor scan has a real violation to observe.
const DELTA_TEXT = "z".repeat(1250);
const STREAM_EVENTS = [
  JSON.stringify({ type: "response.created", response: { id: "resp_1010" } }),
  JSON.stringify({
    type: "response.output_text.delta",
    delta: `sure thing ${FORBIDDEN_WORD}: `,
  }),
  ...Array.from({ length: 220 }, () =>
    JSON.stringify({ type: "response.output_text.delta", delta: DELTA_TEXT }),
  ),
  JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_1010",
      status: "completed",
      usage: { input_tokens: 7, output_tokens: 9 },
    },
  }),
  "[DONE]",
];

function guardrailBody(enforcementMode: "block" | "monitor") {
  return {
    name: "gr-1010-output",
    enabled: true,
    hook_point: "output",
    enforcement_mode: enforcementMode,
    kind: "keyword",
    patterns: [{ kind: "literal", value: FORBIDDEN_WORD }],
  };
}

function counterValue(scrape: string, series: string): number {
  return scrape
    .split("\n")
    .filter((line) => line === series || line.startsWith(`${series} `))
    .map((line) => Number(line.trim().split(/\s+/).at(-1)))
    .filter((value) => !Number.isNaN(value))
    .reduce((sum, value) => sum + value, 0);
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
        Object.entries(labels).every(([key, value]) =>
          line.includes(`${key}="${value}"`),
        ),
    )
    .map((line) => Number(line.trim().split(/\s+/).at(-1)))
    .filter((value) => !Number.isNaN(value))
    .reduce((sum, value) => sum + value, 0);
}

describe("responses streaming with monitor-mode output guardrail (AIBP-Cloud#1010)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let guardrailId: string | undefined;

  beforeAll(async () => {
