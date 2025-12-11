import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// A gateway whose configuration set does not fit in one gRPC message must
// still boot on it. The data plane reads its whole prefix in a single
// range response at startup, so the transport's decode ceiling is crossed
// by how MANY resources an environment has, not by any one of them being
// large — and crossing it does not heal: the supervisor backs off and
// re-issues the identical oversized range forever, while the snapshot
// cache keeps serving whatever config last fit.
//
// The fixture is therefore many small models, the shape a deployment
// actually grows into, and everything is seeded BEFORE the gateway starts
// so the oversized read is the bootstrap range.

const CALLER_PLAINTEXT = "sk-large-config-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const SERVING_MODEL = "large-config-model";

/**
 * Bulk models seeded beside the serving one. Sized so the raw key+value
 * bytes alone exceed 4 MiB; `seededBytes` below asserts that rather than
 * trusting the arithmetic here.
 */
const BULK_MODEL_COUNT = 20_000;

interface StatusConfig {
  state: string;
