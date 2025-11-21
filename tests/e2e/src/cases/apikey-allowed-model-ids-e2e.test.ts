import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an API key may grant models by resource id (`allowed_model_ids`)
// instead of by name (`allowed_models`). The id form is authoritative
// when present, resolves to whatever name the model currently carries,
// and grants nothing for an id that names no model.
//
// Reference: OpenAI Chat Completions and Models API specs
// (https://platform.openai.com/docs/api-reference/chat/create,
// https://platform.openai.com/docs/api-reference/models/list).

const hash = (plaintext: string) =>
  createHash("sha256").update(plaintext).digest("hex");

const KEYS = {
  idsOnly: "sk-ami-e2e-ids-only",
  wildcard: "sk-ami-e2e-wildcard",
  rename: "sk-ami-e2e-rename",
  conflict: "sk-ami-e2e-conflict",
  partial: "sk-ami-e2e-partial",
  emptyIds: "sk-ami-e2e-empty-ids",
  unresolvedOnly: "sk-ami-e2e-unresolved-only",
  nothing: "sk-ami-e2e-nothing",
  sentinel: "sk-ami-e2e-sentinel",
};

describe("api key allowed_model_ids: grants follow the model id, not its name", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let renameModelId = "";
  let providerKeyId = "";

  const proxy = (plaintext: string) =>
    new ProxyClient(app!.proxyUrl, plaintext);

  const chat = (plaintext: string, model: string) =>
    proxy(plaintext).chat({
      model,
      messages: [{ role: "user", content: "hello" }],
    });

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "ami-e2e-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    providerKeyId = pk.id;
    const model = (display_name: string) =>
      seed!.createModel({
        display_name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });

    const alpha = await model("ami-alpha");
    const beta = await model("ami-beta");
    const wildcard = await model("ami-gpt-*");
    const renamed = await model("ami-before");
