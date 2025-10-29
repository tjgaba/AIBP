import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// #954: deleting or disabling an observability exporter stops its delivery
// pipeline. Each exporter gets a pipeline — a worker task and its queue — the
// first time a request is exported to it. Deleting the exporter already
// stopped it RECEIVING events, but the worker lived until the process exited,
// so a gateway whose exporters churn accumulated them, and the delivery-health
// report the gateway sends its control plane kept listing exporters that no
// longer exist.
//
// The pipeline is stopped by the configuration change itself: the spec sends
// no request between the delete and the assertions, so a stop that waited for
// traffic would never be observed. A third exporter that stays configured is
// the control — it must keep its pipeline and keep delivering.

const CALLER_PLAINTEXT = "sk-exporter-reap-954-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const MODEL = "exporter-reap-model";

describe("a deleted or disabled exporter's pipeline is stopped (#954)", () => {
  let etcdReachable = false;
  let upstream: OpenAiUpstream | undefined;
  let app: SpawnedApp | undefined;
  const receivers: MockOtlp[] = [];

  beforeAll(async () => {
    etcdReachable = await new EtcdClient().ping();
    if (!etcdReachable) return;
    upstream = await startOpenAiUpstream();
  });

  afterAll(async () => {
    await app?.exit();
