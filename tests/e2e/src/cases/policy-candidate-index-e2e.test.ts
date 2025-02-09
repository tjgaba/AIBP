import { createHash, randomUUID } from "node:crypto";
import { expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  EtcdClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

test("policy candidates follow creation, identity edits, fallback conditions and deletion", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) {
    ctx.skip();
    return;
  }
  const upstream = await startOpenAiUpstream();
  let app: SpawnedApp | undefined;
  try {
    app = await spawnApp();
    const prefix = app.etcdPrefix;
    const provider = randomUUID();
    const model = randomUUID();
    const policy = `${prefix}/rate_limit_policies/${randomUUID()}`;
    const callers = [randomUUID(), randomUUID()];
    const secrets = callers.map((id) => `sk-${id}`);
    const key = (secret: string, member: string) => JSON.stringify({
      key_hash: createHash("sha256").update(secret).digest("hex"),
      allowed_models: ["*"], user_id: member,
    });
    await etcd.put(`${prefix}/provider_keys/${provider}`, JSON.stringify({
      provider: "openai", adapter: "openai", display_name: "candidate-provider",
      secret: "sk-mock", api_base: `${upstream.baseUrl}/v1`,
    }));
    await etcd.put(`${prefix}/models/${model}`, JSON.stringify({
      display_name: "candidate-model", provider: "openai", model_name: "gpt-4o-mini",
      provider_key_id: provider,
    }));
    const conditional = (conditions: unknown[]) => JSON.stringify({
      name: "candidate-policy", conditions, limits: { rpd: 1 },
    });
