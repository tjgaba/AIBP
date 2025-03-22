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
import { harnessRequest } from "../harness/http.js";

const CALLER_PLAINTEXT = "sk-request-id-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

describe("request id e2e: gateway-generated request IDs are UUIDs", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let chatUpstream: OpenAiUpstream | undefined;
  let embeddingsUpstream: OpenAiUpstream | undefined;
  let messagesUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    chatUpstream = await startOpenAiUpstream();
    embeddingsUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        object: "list",
        data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
        model: "text-embedding-3-small",
        usage: { prompt_tokens: 1, total_tokens: 1 },
      },
    });
    messagesUpstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "msg_01",
        type: "message",
        role: "assistant",
        content: [{ type: "text", text: "ok" }],
        model: "claude-3-5-haiku-20241022",
        stop_reason: "end_turn",
        usage: { input_tokens: 1, output_tokens: 1 },
      },
    });

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const chatPk = await seed.createProviderKey({
      display_name: "request-id-chat-pk",
      secret: "sk-mock",
      api_base: `${chatUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "request-id-chat",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: chatPk.id,
    });

    const embeddingsPk = await seed.createProviderKey({
      display_name: "request-id-embeddings-pk",
