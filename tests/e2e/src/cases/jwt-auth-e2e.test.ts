import { createHash } from "node:crypto";
import { setTimeout as sleep } from "node:timers/promises";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  agentClaims,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockIdp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type MockIdp,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: inbound OIDC/JWT authentication (AIBP-Cloud#1080, #1081).
//
// The environment trusts a mock identity provider (`oidc_providers`
// row); API keys carry `jwt_subject` bindings. Pinned journeys:
//
//   1. A valid agent JWT authenticates and runs as its bound key —
//      the key's allowed_models and rate_limit apply unchanged.
//   2. Expired / tampered / wrong-audience / cross-issuer / exp-less
//      tokens are all rejected before the upstream is touched, with
//      stable `error.code` values.
//   3. required_scopes and bound_claims reject entitlement gaps with
//      403, distinct from the 401 credential failures.
//   4. A valid token whose identity has no bound key is rejected
//      (`jwt_identity_unmapped`) — never an anonymous pass.
//   5. IdP key rotation is picked up without a gateway restart.
//   6. Deleting the trust provider fails closed.
//   7. `/v1/messages` renders the Anthropic error envelope.
//   8. Auth decisions surface on `aibp_auth_decisions_total`.
//   9. Without any trust provider, a JWT-shaped bearer falls through
//      to the API-key path (and dotted custom keys keep working even
//      with a provider configured).
//
// References:
// - RFC 7519 (JWT) §4.1 registered claims
//   <https://datatracker.ietf.org/doc/html/rfc7519#section-4.1>
// - RFC 7517 (JWK) <https://datatracker.ietf.org/doc/html/rfc7517>
// - OIDC Discovery 1.0 §4 <https://openid.net/specs/openid-connect-discovery-1_0.html#ProviderConfig>

const MODEL = "jwt-auth-model";
const OTHER_MODEL = "jwt-auth-other-model";

function chatBody(model = MODEL): string {
  return JSON.stringify({
    model,
    messages: [{ role: "user", content: "jwt auth probe" }],
  });
}

async function chat(
  app: SpawnedApp,
  token: string,
  model = MODEL,
): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${token}`,
      "content-type": "application/json",
    },
    body: chatBody(model),
  });
}

async function errorCode(res: Response): Promise<string | undefined> {
  const body = (await res.json()) as { error?: { code?: string } };
  return body.error?.code;
}

describe("jwt auth e2e: OIDC trust providers + jwt_subject key binding", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let idp: MockIdp | undefined;
  let idp2: MockIdp | undefined;
  let seed: SeedClient | undefined;
  let providerId: string | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    idp = await startMockIdp();
    idp2 = await startMockIdp();
    app = await spawnApp({});
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "jwt-auth-pk",
      api_key: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    for (const name of [MODEL, OTHER_MODEL]) {
      await seed.createModel({
        display_name: name,
        provider: "openai",
        model_name: "gpt-4o-mini",
        provider_key_id: pk.id,
      });
    }

    // The trusted provider, pinned to a direct jwks_uri. Requires the
    // `ai.access` scope and a department bound claim.
    const provider = await seed.createOidcProvider({
      name: "mock-idp",
      issuer: idp.url,
      audiences: ["aibp-gateway"],
      jwks_uri: idp.jwksUrl,
      required_scopes: ["ai.access"],
      bound_claims: { department: "ai-lab" },
    });
    providerId = provider.id;

    // A second provider resolved via OIDC discovery (no jwks_uri).
    await seed.createOidcProvider({
      name: "mock-idp-discovery",
      issuer: idp2.url,
      audiences: ["aibp-gateway"],
    });

    // agent-1 → a key allowed MODEL only, bound to mock-idp. NOT
    // rate-limited: 200-expecting tests share this identity, so its
    // budget must not be exhaustible by earlier requests. The pair
    // (jwt_provider, jwt_subject) is what a token resolves against.
    await seed.createApiKey({
      key_hash: createHash("sha256").update("sk-jwt-agent-1").digest("hex"),
      allowed_models: [MODEL],
      jwt_subject: "agent-1",
      jwt_provider: "mock-idp",
    });
    // agent-rl → a dedicated rpm=2 key the rate-limit test can exhaust
    // in isolation, so the coupling that flaked the shared key is gone.
    await seed.createApiKey({
      key_hash: createHash("sha256").update("sk-jwt-agent-rl").digest("hex"),
      allowed_models: ["*"],
      jwt_subject: "agent-rl",
      jwt_provider: "mock-idp",
      rate_limit: { rpm: 2 },
    });
    // agent-2 under mock-idp, unrestricted models.
    await seed.createApiKey({
      key_hash: createHash("sha256").update("sk-jwt-agent-2").digest("hex"),
      allowed_models: ["*"],
      jwt_subject: "agent-2",
      jwt_provider: "mock-idp",
    });
    // A DISTINCT key with the SAME subject "agent-2" but bound to the
    // discovery provider — proves subjects are namespaced by provider
    // (audit H1): a token from mock-idp-discovery resolves here, not to
    // the mock-idp agent-2 key above.
    await seed.createApiKey({
      key_hash: createHash("sha256").update("sk-jwt-agent-2-disc").digest("hex"),
      allowed_models: ["*"],
      jwt_subject: "agent-2",
      jwt_provider: "mock-idp-discovery",
    });
    // agent-disabled → a disabled key under mock-idp.
    await seed.createApiKey({
      key_hash: createHash("sha256").update("sk-jwt-agent-3").digest("hex"),
      allowed_models: ["*"],
      jwt_subject: "agent-disabled",
      jwt_provider: "mock-idp",
      disabled: true,
    });

    // The final key proves all JWT bindings are applied without testing JWT auth.
    const readyKey = "sk-jwt-ready-probe";
    await seed.createApiKey({
      key_hash: createHash("sha256").update(readyKey).digest("hex"),
      allowed_models: [],
    });
    const proxy = new ProxyClient(app.proxyUrl, readyKey);
    await waitConfigPropagation(async () => (await proxy.listModels()).status === 200);
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await idp?.close();
    await idp2?.close();
  });

