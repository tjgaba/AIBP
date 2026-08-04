import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// Issue #890: extra metric dimensions —
//  req-1 `stream` label on the request/duration series,
//  req-2 `is_fallback` label + the request counter now also counting
//        FAILED requests (so a success rate is computable),
//  req-3 readable `provider_key_name` + `user_name` alongside the ids,
//  req-4 a dedicated bounded `aibp_llm_tokens_by_client_total{client_type}`.
const CALLER_PLAINTEXT = "sk-dims-890-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PK_NAME = "prom890-pk";
const USER_NAME = "alice-890";
const USER_ID = "member-890";
const NONSTREAM_MODEL = "dims890-nonstream";
const STREAM_MODEL = "dims890-stream";
const ERROR_MODEL = "dims890-error";

describe("metrics dimensions #890 e2e", () => {
  let app: SpawnedApp | undefined;
  let nonStreamUpstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let errorUpstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    nonStreamUpstream = await startOpenAiUpstream({ nonStreamBody: responseBody() });
    streamUpstream = await startOpenAiUpstream({
      streamEvents: streamEvents(),
      // Small per-event delay so the stream is genuinely incremental and
      // TTFT is measurable (> 0).
      eventDelayMs: 2,
    });
    errorUpstream = await startOpenAiUpstream({
      status: 500,
      errorBody: { error: { message: "boom" } },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const nsPk = await seed.createProviderKey({
      display_name: PK_NAME,
      secret: "sk-mock",
      api_base: `${nonStreamUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: NONSTREAM_MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: nsPk.id,
    });

    const stPk = await seed.createProviderKey({
      display_name: `${PK_NAME}-stream`,
      secret: "sk-mock",
      api_base: `${streamUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: STREAM_MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: stPk.id,
    });

    const errPk = await seed.createProviderKey({
      display_name: `${PK_NAME}-error`,
