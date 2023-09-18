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

// E2E for AIBP-Cloud#1368: a usage row's `occurred_at` carries
// milliseconds. With whole seconds every row a request writes — each
// attempt of a failover, and any other request finished in the same
// second — tied on the one column the Logs view orders by, so their order
// was arbitrary. The stamp is RFC 3339 in UTC with exactly three
// fractional digits, on every endpoint family; two are driven here and
// read back off a real Aliyun-SLS export, which ships the field verbatim.

const CALLER_PLAINTEXT = "sk-occurred-at-millis-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const LOGSTORE = "occurred-at-millis";
const MODEL = "oam-model";

const MILLIS_RFC3339_UTC = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;

describe("usage occurred_at has millisecond precision (AIBP-Cloud#1368)", () => {
  let upstream: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let app: SpawnedApp | undefined;
  let etcdReachable = false;
  const auth = { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
