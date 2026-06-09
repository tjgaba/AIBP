import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: `enforcement_mode: "monitor"` observes a guardrail violation WITHOUT
// blocking the request (issue 788 P1-3). The same keyword rule that 422s in
// the default "block" mode must let the forbidden-word request through —
// 200 + a real upstream hit — once flipped to monitor.
//
// The block→monitor flip is what makes this test non-racy: step 1 proves the
// rule is loaded and actively blocking, so step 3's transition to 200 can
// only mean monitor mode took effect (not "guardrail not loaded yet").

const CALLER_PLAINTEXT = "sk-gr-monitor-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FORBIDDEN_WORD = "supersecret";

function guardrailBody(enforcementMode: "block" | "monitor") {
  return {
    name: "gr-monitor-e2e",
    enabled: true,
    hook_point: "input",
    enforcement_mode: enforcementMode,
    kind: "keyword",
    patterns: [{ kind: "literal", value: FORBIDDEN_WORD }],
  };
}

describe("guardrail e2e: enforcement_mode monitor observes without blocking", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let guardrailId: string | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

