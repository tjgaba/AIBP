import { createHash } from "node:crypto";
import { request as httpRequest } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { harnessRequest } from "../harness/http.js";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const KEY = "sk-url-rewrite-routing";
const BODY = { model: "chat-alias", messages: [{ role: "user", content: "hello" }] };

function absoluteRequest(proxyUrl: string, authority: string, host: string) {
  return new Promise<{ status: number | undefined; body: string }>((resolve, reject) => {
    const req = httpRequest(proxyUrl, {
      method: "POST", path: `http://${authority}/chat`, agent: false,
      signal: AbortSignal.timeout(5000),
      headers: { host, authorization: `Bearer ${KEY}`, "content-type": "application/json" },
    }, (res) => {
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (chunk) => { body += chunk; });
      res.on("end", () => resolve({ status: res.statusCode, body }));
      res.on("error", reject);
    });
    req.on("error", reject);
    req.end(JSON.stringify(BODY));
  });
}

describe("URL rewrite precedes every route and respects host scope", () => {
  let app: SpawnedApp | undefined;
  let agent: OpenAiUpstream | undefined;
  let llm: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    agent = await startOpenAiUpstream({ nonStreamBody: { servedBy: "agent" } });
    llm = await startOpenAiUpstream();
    app = await spawnApp({
      extraEnv: {
        AIBP_PROXY__URL_REWRITES: JSON.stringify([
          { hosts: ["gw.example.com"], match: "^/(?:pjt/)?chat$", rewrite: "/v1/chat/completions" },
          { hosts: ["*.tenant.example.com"], match: "^/chat$", rewrite: "/rewritten/chat" },
          { match: "^/legacy/(.*)$", rewrite: "/rewritten/$1" },
          { match: "^/rewritten/.*$", rewrite: "/must-not-cascade" },
        ]),
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({
      display_name: "rewrite-provider", api_key: "upstream-secret", api_base: `${llm.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "chat-alias", provider: "openai", model_name: "upstream-model",
      provider_key_id: pk.id,
    });
    for (const [prefix, mount] of [["/pjt", "/path"], ["/rewritten", "/path"], ["/chat", "/unchanged"]]) {
      await seed.createPassthroughRoute({
        name: `path-${prefix.slice(1)}`, path_prefix: prefix,
        target_url: `${agent.baseUrl}${mount}`, credential_mode: "forward_client",
      });
    }
    await seed.createPassthroughRoute({
      name: "host-route",
      hosts: ["relay.example.com", "other.example.com", "*.tenant.example.com"],
      target_url: `${agent.baseUrl}/host`, credential_mode: "forward_client",
    });
    await seed.createPassthroughRoute({
