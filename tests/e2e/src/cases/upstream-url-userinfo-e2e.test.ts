import { createHash } from "node:crypto";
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

// E2E: an Azure OpenAI provider key whose `api_base` carries userinfo is
// used as configured — the request reaches the upstream, with the
// userinfo turned into whatever the HTTP client makes of it.

const CALLER = "sk-upstream-url-userinfo";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const MODEL = "azure-userinfo";

describe("configured upstream URL with userinfo is used as configured", () => {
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
      display_name: "azure-userinfo-pk",
      provider: "azure-openai",
      adapter: "azure-openai",
      secret: "az-key",
      api_base: upstream.baseUrl.replace("http://", "http://proxy-user:proxy-pw@"),
