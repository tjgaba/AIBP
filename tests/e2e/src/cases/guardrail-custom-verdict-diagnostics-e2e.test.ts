import { createHash, randomUUID } from "node:crypto";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a kind=custom script that MISBEHAVES must not be mistakable for a
// content policy that is WORKING.
//
// The reported defect: a script returning `{action: "allow"}` — the obvious
// word for "let it through", but not one of the accepted actions — fell into
// the unknown-action arm, which is a script FAILURE, and the release's
// fail-closed default turned every failure into a block. The caller got
// `422 request blocked by content policy (guardrail '<name>')`: byte for byte
// the response a correctly-firing policy produces. So the operator's whole
// traffic was refused, and nothing the caller, the logs, or a dashboard
// showed said "your script is broken" rather than "your policy is busy".
//
// Fixed on four surfaces, all asserted here against a real aibp binary
// running real scripts:
//   1. `allow` is an accepted synonym of `none` — the reported script works.
//   2. A script fault still refuses (fail-closed is right: a hook that did
//      not produce a verdict has not screened anything), but the caller's
//      message says the guardrail could not evaluate the request, and the
//      envelope carries `error.code = "guardrail_unavailable"` — while a
//      genuine content block keeps its old message and carries no code.
//   3. The gateway logs name the offending action AND the accepted
//      vocabulary, so the fix is readable off one log line.
//   4. The latency histogram separates the failure modes by `error_type`
//      (`custom_unknown_action` / `custom_no_verdict`), so a dashboard
//      stops counting a broken script as policy volume.

const CALLER = "sk-custom-verdict-diag-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const BLOCK_MARKER = "customverdictblockmarker";

/** model name → the script its guardrail runs. */
const CASES = {
  "cvd-allow": `
export function checkInput() {
  return { action: "allow" };
}`,
  "cvd-none": `
export function checkInput(ctx) {
  if (ctx.text.includes("${BLOCK_MARKER}")) {
    return { action: "block", reason_code: "R-1" };
  }
  return { action: "none" };
}`,
  "cvd-unknown": `
export function checkInput() {
  return { action: "permit" };
}`,
  "cvd-noreturn": `
export function checkInput() {
  // falls off the end — decides nothing
}`,
  "cvd-empty": `
export function checkInput() {
  return {};
}`,
} as const;

type CaseModel = keyof typeof CASES;

function guardrailCount(scrape: string, labels: Record<string, string>): number {
  let sum = 0;
  for (const line of scrape.split("\n")) {
    if (!line.startsWith("aibp_guardrail_latency_seconds_count{")) continue;
    if (!Object.entries(labels).every(([k, v]) => line.includes(`${k}="${v}"`))) {
      continue;
    }
    const v = parseFloat(line.split("}").at(-1)?.trim() ?? "");
    if (!Number.isNaN(v)) sum += v;
  }
  return sum;
}

describe("custom guardrail e2e: a broken script is distinguishable from an enforcing policy", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcd: EtcdClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-clean",
        object: "chat.completion",
