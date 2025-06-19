import { createHash, randomUUID } from "node:crypto";
import { expect, test } from "vitest";
import {
  agentClaims, EtcdClient, ProxyClient, SeedClient, spawnApp,
  startMockIdp, startOpenAiUpstream, waitConfigPropagation,
  type MockIdp, type OpenAiUpstream, type SpawnedApp,
} from "../harness/index.js";

test("warmed JWT bindings follow key edits, revocation, ambiguity and claim fallback", async (ctx) => {
  const etcd = new EtcdClient();
  if (!(await etcd.ping())) { ctx.skip(); return; }
  let app: SpawnedApp | undefined;
  let idp: MockIdp | undefined;
  let upstream: OpenAiUpstream | undefined;
  const errors: unknown[] = [];
  try {
    upstream = await startOpenAiUpstream();
    idp = await startMockIdp();
    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const pk = await seed.createProviderKey({ display_name: "jwt-updates-pk", api_key: "sk-mock", api_base: `${upstream.baseUrl}/v1` });
    for (const name of ["direct-model", "fallback-model"]) {
      await seed.createModel({ display_name: name, provider: "openai", model_name: "gpt-4o-mini", provider_key_id: pk.id });
    }
    await seed.createOidcProvider({ name: "provider", issuer: idp.url, audiences: ["aibp-gateway"], jwks_uri: idp.jwksUrl });
    const fallback = await seed.createApiKey({ key_hash: createHash("sha256").update("fallback").digest("hex"), allowed_models: ["fallback-model"] });
    await seed.createClaimMapping({ name: "fallback", jwt_provider: "provider", priority: 1,
      match: [{ claim: "department", op: "exact", values: ["test"] }], resolve: { api_key_id: fallback.id } });
    const binding = await seed.createApiKey({
      key_hash: createHash("sha256").update("bound").digest("hex"), allowed_models: ["direct-model"],
      jwt_provider: "provider", jwt_subject: "subject",
    });
    // An ordinary final key proves each entire update has landed without exercising JWT resolution.
    const applied = async () => {
      const secret = `sk-ready-${randomUUID()}`;
      await seed.update("api_keys", marker, { key_hash: createHash("sha256").update(secret).digest("hex"), allowed_models: [] });
      const proxy = new ProxyClient(app!.proxyUrl, secret);
      await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
    };
    const marker = randomUUID();
    const token = (subject = "subject") => idp!.sign(agentClaims(idp!.url, { sub: subject, department: "test" }));
