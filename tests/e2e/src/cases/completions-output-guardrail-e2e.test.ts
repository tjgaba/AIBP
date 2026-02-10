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

// E2E for #911 finding [23]: /v1/completions must run OUTPUT guardrails, not
// just the input hook. Pre-fix the model's completion text was relayed
// unscanned, so a keyword/DLP block enforced on /v1/chat/completions was
// bypassable by moving the response leg to the legacy completions surface.
// This drives an innocent prompt at an upstream that emits a forbidden word in
// its completion `text`; the output guardrail must turn it into a redacted
// content_filter 422 that never carries the forbidden word. Pre-fix the caller
// received a 200 with the leaked text.

const CALLER_PLAINTEXT = "sk-cmpl-out-gr-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FORBIDDEN_WORD = "leakedsecret";
const GUARDRAIL_NAME = "cmpl-out-gr-keyword";

describe("completions output guardrail (#911 [23])", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Legacy /v1/completions response shape, carrying the forbidden word in
    // the choice `text` — the caller's prompt is innocent, the forbidden
    // content originates from the model.
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-leak",
