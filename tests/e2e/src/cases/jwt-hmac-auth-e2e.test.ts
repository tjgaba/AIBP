import {
  createHash,
  createPublicKey,
  randomUUID,
  type JsonWebKey as CryptoJsonWebKey,
} from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  agentClaims,
  EtcdClient,
  ProxyClient,
  SeedClient,
  signHs,
  scrapeMetrics,
  spawnApp,
  startMockIdp,
  startOpenAiUpstream,
  startRestUpstream,
  sumMetric,
  waitConfigPropagation,
  type MockIdp,
  type OpenAiUpstream,
  type RestUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: shared-secret (HMAC) inbound JWT authentication.
//
// A trust provider that carries `hmac_secret` verifies HS256/384/512
// tokens against that secret instead of fetching a JWKS. Tokens are
// minted out of band — there is no identity provider to stand up — so
// `issuer` and `audiences` become optional on the provider, and a
// provider that declares no issuer is reached by trial rather than by
// the token's `iss`.
//
// Pinned journeys:
//
//   1. An issuer-less shared-secret provider accepts a token carrying
//      neither `iss` nor `aud`, and binds it to an API key through the
//      identity claim.
//   2. A shared-secret provider that DOES pin `issuer` / `audiences`
//      enforces both, exactly as a JWKS provider does.
//   3. The wrong secret, and an expired token, are both rejected.
//   4. Algorithm confusion is refused in both directions: an RS256
//      token never reaches a shared-secret provider, and an HS token —
//      including one signed with a JWKS provider's own published public
//      key — never reaches a JWKS provider.
//   5. `iss` binds: a token naming a JWKS provider is refused there and
//      is NOT retried against a shared-secret provider that would have
//      accepted it.
//   6. Trial order, and no bound on it: with nine issuer-less
//      providers, a token that verifies only against the ninth is
//      accepted.
//   7. A provider row that could not verify anything is rejected at
//      load, and the valid rows keep serving.
//   8. The secret reaches neither `/status/config` nor the process log.
//   9. The same verification governs a non-`/v1` surface (a passthrough
//      route), because authentication is one shared path.
//
// References:
// - RFC 7515 (JWS) §3 <https://datatracker.ietf.org/doc/html/rfc7515>
// - RFC 7518 (JWA) §3.2, HMAC key length
//   <https://datatracker.ietf.org/doc/html/rfc7518#section-3.2>

const MODEL = "hmac-jwt-model";
const ROUTE_PREFIX = "/hmac-passthrough";

// Distinct 32+ byte secrets. `SECRET_UNKNOWN` is configured on no
// provider — it is the "wrong secret" a forged token is signed with.
const SECRET_FIRST = "first-provider-shared-secret-000001";
const SECRET_SECOND = "second-provider-shared-secret-00002";
const SECRET_PINNED = "pinned-provider-shared-secret-00003";
const SECRET_UNKNOWN = "not-configured-anywhere-secret-00004";

// Issuer-less providers seeded between `hmac-first` and `hmac-second`,
// holding secrets nothing signs with. They make `hmac-second` the ninth
// trial candidate, past the eight the trial list used to stop at.
const ISSUERLESS_PADDING = 7;

const PINNED_ISSUER = "https://pinned.hmac.test";
const PINNED_AUDIENCE = "aibp-pinned";

function hmacClaims(extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    sub: "agent-first",
    exp: Math.floor(Date.now() / 1000) + 3600,
    ...extra,
  };
}

async function chat(app: SpawnedApp, token: string): Promise<Response> {
  return fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${token}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model: MODEL,
      messages: [{ role: "user", content: "hmac jwt probe" }],
    }),
  });
}

async function errorCode(res: Response): Promise<string | undefined> {
  const body = (await res.json()) as { error?: { code?: string } };
  return body.error?.code;
}

/**
 * Denials for one reason class so far.
 *
 * The caller-visible envelope collapses several denial reasons onto the
 * same `401 jwt_invalid`, so a status assertion cannot tell WHY a token
 * was refused — and for the algorithm guards, "refused for the right
 * reason" is the whole contract. `aibp_auth_decisions_total` carries
 * the reason, so a delta on it is the assertion that can actually fail.
 */
async function denials(app: SpawnedApp, reason: string): Promise<number> {
  return sumMetric(await scrapeMetrics(app.metricsUrl), "aibp_auth_decisions_total", {
    method: "jwt",
    result: "denied",
    reason,
  });
}

/**
 * The mock identity provider's published signing key, rendered as the
 * SPKI PEM an algorithm-confusion attack would use as an HMAC secret:
 * the verifier is asked to treat public material as a shared key.
 */
async function publishedPublicKeyPem(idp: MockIdp): Promise<string> {
  const jwks = (await (await fetch(idp.jwksUrl)).json()) as {
    keys: CryptoJsonWebKey[];
  };
  return createPublicKey({ key: jwks.keys[0], format: "jwk" })
    .export({ type: "spki", format: "pem" })
    .toString();
}

describe("jwt auth e2e: shared-secret (HMAC) trust providers", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let rest: RestUpstream | undefined;
  let idp: MockIdp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let jwksPublicKeyPem = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
