import { createHash } from "node:crypto";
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

// AIBP-Cloud#1317: `aibp_usage_events_emitted_total` carried only
// handler / status_code / inbound_protocol, and
// `aibp_usage_event_drops_total` only `reason`. So an environment with
// several models — or one provider fronted by several ProviderKeys —
// could not tell which of them was still producing usage telemetry, and
// could not tell whose records a drop had lost: `emitted == delivered +
// dropped` only held after summing every dimension away.
//
// The drops half is directly observable here: a standalone gateway wires
// no CP sink, so every emit is also a `sink_disabled` drop. That is the
// scenario the labels exist for — the same request, counted on both
// sides, has to name the same model and key.
//
// The same issue asked for `aibp_proxy_client_cancelled_requests_total`,
// which had `endpoint` alone: its whole purpose is answering "which model
// do callers give up waiting on", and it could not.
const CALLER_PLAINTEXT = "sk-usage-attr-1317";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PK_NAME = "usage1317-pk";
const EMBED_PK_NAME = "usage1317-embed-pk";
const MSG_PK_NAME = "usage1317-messages-pk";
const RESP_PK_NAME = "usage1317-responses-pk";
const SLOW_PK_NAME = "usage1317-slow-pk";
const MODEL = "usage1317-chat";
const EMBED_MODEL = "usage1317-embed";
const MSG_MODEL = "usage1317-messages";
const RESP_MODEL = "usage1317-responses";
const SLOW_MODEL = "usage1317-slow";

describe("usage-event and cancel attribution #1317 e2e", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let slowUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    const fast = await startOpenAiUpstream({ nonStreamBody: chatBody() });
    // Headers withheld long enough that the caller can hang up while the
    // gateway is still waiting — the head-phase cancel this counter exists
    // for.
    const slow = await startOpenAiUpstream({
      nonStreamBody: chatBody(),
      responseDelayMs: 10_000,
    });
    // The mock answers every route with one canned body, so the embeddings
    // family needs its own upstream to return an embeddings-shaped one.
    const embeddings = await startOpenAiUpstream({ nonStreamBody: embeddingBody() });
    const responses = await startOpenAiUpstream({ nonStreamBody: responsesBody() });
    upstreams.push(fast, slow, embeddings, responses);
    slowUpstream = slow;

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const fastPk = await seed.createProviderKey({
      display_name: PK_NAME,
      secret: "sk-mock",
      api_base: `${fast.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: fastPk.id,
    });
    const embedPk = await seed.createProviderKey({
      display_name: EMBED_PK_NAME,
      secret: "sk-mock",
      api_base: `${embeddings.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: EMBED_MODEL,
      provider: "openai",
      model_name: "text-embedding-3-small",
      provider_key_id: embedPk.id,
    });
    // `/v1/messages` bridges an Anthropic-shape request onto this
    // OpenAI upstream, so it reuses the chat-shaped mock.
    const msgPk = await seed.createProviderKey({
      display_name: MSG_PK_NAME,
      secret: "sk-mock",
      api_base: `${fast.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: MSG_MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: msgPk.id,
    });
    const respPk = await seed.createProviderKey({
      display_name: RESP_PK_NAME,
      secret: "sk-mock",
      api_base: `${responses.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: RESP_MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: respPk.id,
    });
    const slowPk = await seed.createProviderKey({
      display_name: SLOW_PK_NAME,
      secret: "sk-mock",
      api_base: `${slow.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: SLOW_MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: slowPk.id,
    });

    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [MODEL, SLOW_MODEL, EMBED_MODEL, MSG_MODEL, RESP_MODEL],
    });

    // The caller key is seeded last, so `GET /v1/models` answering 200 implies
    // every model and ProviderKey above is already in the snapshot. Gating on
    // a request that exercises the behavior under test would make a handler
    // regression surface as a propagation timeout (tests/e2e/AGENTS.md).
