import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// AIBP-Cloud#562: an `enforcement_mode: monitor` guardrail must surface
// what it WOULD have done on the request's usage event
// (`guardrail_monitor_hits`), not just in gateway logs — that record is
// what lets an operator stage a policy, audit its hit rate in the
// dashboard, and only then flip it to `block`. We attach a monitor-mode
// kind=pii guardrail (email → mask, china_id_card → block), drive both
// detector classes, and read the emitted usage events through a real
// `aliyun_sls` exporter (metadata_only) against a mock SLS endpoint:
// - the email prompt reaches the upstream UNMASKED (monitor never
//   rewrites) but the event carries a `would_mask` hit with the email
//   detector count;
// - the ID-card prompt returns 200 (monitor never blocks) but the event
//   carries a `would_block` hit naming the detector;
// - the matched values themselves never appear in the event (#153).

const CALLER_PLAINTEXT = "sk-monitor-telemetry-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const META_LOGSTORE = "monitor-telemetry-events";

const EMAIL = "carol@example.com";
const CN_ID = "11010519491231002X"; // valid ISO 7064 MOD 11-2 check digit
const GUARD_NAME = "monitor-telemetry-guard";

describe("guardrail monitor-hit telemetry: would_block/would_mask on usage events", () => {
  let upstream: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let app: SpawnedApp | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-monitor",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "a plain reply" },
            finish_reason: "stop",
          },
