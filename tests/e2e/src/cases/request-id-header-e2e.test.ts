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

// E2E: every proxy response must carry `x-aibp-request-id` so a client
// can correlate its response to the usage event (both key on the id).
// In v0.3.0 the header was set only by some handlers (rerank,
// passthrough) and missing from chat / completions / embeddings /
// responses / messages — QA finding. The `ensure_request_id` middleware
// now stamps it on every response (including short-circuited 4xx), and
// the id is the same one the handler attributes its usage event to.

const VALID_PLAINTEXT = "sk-request-id-e2e-valid";
const VALID_KEY_HASH = createHash("sha256")
  .update(VALID_PLAINTEXT)
  .digest("hex");
const UNKNOWN_PLAINTEXT = "sk-request-id-e2e-unregistered";

const REQUEST_ID_HEADER = "x-aibp-request-id";
const UUID_PATTERN =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

describe("data plane stamps x-aibp-request-id on every response", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "request-id-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "request-id-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
