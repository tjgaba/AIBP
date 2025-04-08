import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// A request that never reached an upstream reports no upstream latency.
//
// `upstream_latency_ms` times one upstream attempt, and 0 means "not
// measured" all the way to the console. A request turned down before its
// first attempt (an input guardrail block, an unknown model) and a response
// served from the cache contacted no upstream, so their rows must carry 0
// there — not the gateway's own handling time dressed up as an upstream
// call. What the caller waited for (`downstream_latency_ms`) is unaffected:
// a cache hit still reports it, and a refused request records it exactly as
// a request whose upstream failed does.
//
// Read off the Aliyun SLS exporter, which writes every UsageEvent field.

const CALLER = "sk-nondispatched-latency";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "nondispatched-latency";
const FORBIDDEN = "forbidden-nondispatched-word";

const upstreamLatency = (row: Map<string, string>) => Number(row.get("upstream_latency_ms") ?? 0);
// The exporter writes the field even at 0; reading it raw keeps a row that
// lost the field from passing as "not measured".
const unmeasured = (row: Map<string, string>) => row.get("upstream_latency_ms");
const downstreamLatency = (row: Map<string, string>) =>
  Number(row.get("downstream_latency_ms") ?? 0);

describe("rows that reached no upstream carry no upstream latency", () => {
  let etcdReachable = false;
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let okUpstream: OpenAiUpstream | undefined;
  let failingUpstream: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    okUpstream = await startOpenAiUpstream({ responseDelayMs: 20 });
    failingUpstream = await startOpenAiUpstream({ status: 500, responseDelayMs: 20 });
    sls = await startMockSls();
