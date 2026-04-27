import { createHash, randomUUID } from "node:crypto";
import { createServer, type ServerResponse } from "node:http";
import { once } from "node:events";
import { expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, spawnApp, waitConfigPropagation, type SpawnedApp,
} from "../harness/index.js";

test("configuration replacement preserves held requests and accepts cancellation", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) {
    ctx.skip();
    return;
  }
  const held: ServerResponse[] = [];
  const upstream = createServer((req, res) => {
    req.resume();
    req.on("end", () => held.push(res));
  });
  upstream.listen(0, "127.0.0.1");
  await once(upstream, "listening");
  const address = upstream.address();
  if (!address || typeof address === "string") throw new Error("missing upstream port");
  let app: SpawnedApp | undefined;
  const controllers: AbortController[] = [];
  const finish = (response: ServerResponse) => {
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({
      id: "held-response", object: "chat.completion", model: "gpt-4o-mini",
      choices: [{ index: 0, message: { role: "assistant", content: "complete" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    }));
  };
  try {
    app = await spawnApp();
    const prefix = app.etcdPrefix;
    const provider = randomUUID();
    const modelId = randomUUID();
    await etcd.put(`${prefix}/provider_keys/${provider}`, JSON.stringify({
      provider: "openai", adapter: "openai", display_name: "held-provider",
      secret: "sk-mock", api_base: `http://127.0.0.1:${address.port}/v1`,
    }));
    const putModel = (revision: number) => etcd.put(`${prefix}/models/${modelId}`, JSON.stringify({
      display_name: `held-model-${revision}`, provider: "openai",
      model_name: "gpt-4o-mini", provider_key_id: provider,
    }));
    const secret = `sk-retire-${randomUUID()}`;
