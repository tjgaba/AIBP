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

// The follow-up half of AIBP-Cloud#1234. Where that fixed the request
// counters, the token families had the same gap in three different shapes:
//
//   aibp_llm_{input,output,total}_tokens_total  chat + messages
//   aibp_llm_tokens_by_client_total             chat + messages + responses
//   aibp_tokens_consumed_total (legacy)         chat ALONE
//
// So a gateway that billed a customer for /v1/embeddings reported none of
// those tokens. These specs pin the per-endpoint coverage.

const CALLER_PLAINTEXT = "sk-token-metrics-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const RESP_MODEL = "tokmetrics-resp";
const EMBED_MODEL = "tokmetrics-embed";

describe("token metrics endpoint coverage e2e", () => {
  let app: SpawnedApp | undefined;
  let respUpstream: OpenAiUpstream | undefined;
  let embedUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    respUpstream = await startOpenAiUpstream({ nonStreamBody: responsesBody() });
    embedUpstream = await startOpenAiUpstream({ nonStreamBody: embeddingBody() });
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    for (const [name, up] of [
      [RESP_MODEL, respUpstream],
      [EMBED_MODEL, embedUpstream],
    ] as const) {
      const pk = await seed.createProviderKey({
        display_name: `${name}-pk`,
        secret: "sk-mock",
        api_base: `${up.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
    }
    await seed.createApiKey({
