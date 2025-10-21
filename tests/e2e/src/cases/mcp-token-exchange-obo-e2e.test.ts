import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  agentClaims,
  EtcdClient,
  pickFreePort,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startMockIdp,
  startMockSls,
  startOpenAiUpstream,
  startRestUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type McpUpstream,
  type MockIdp,
  type MockSls,
  type OpenAiUpstream,
  type RestUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `auth_type: oauth2_token_exchange` with `token_exchange_profile:
// entra_obo` — the gateway exchanges the caller's own verified token for
// an upstream token (Microsoft Entra ID On-Behalf-Of) and presents that
// upstream instead.
//
// A mock Entra token endpoint records every exchange it receives. Pinned:
//
//   1. The exchange form is exactly the OBO `jwt-bearer` grant with the
//      caller's JWT as `assertion`; the minted token reaches the upstream
//      and the caller's JWT never does; a second call reuses the cached
//      token; a different caller gets its own exchange.
//   2. Only a token the gateway verified through a JWT trust provider on
//      the request is a subject. An API-key caller — and a caller admitted
//      with `x-aibp-api-key` whose `Authorization` holds a perfectly valid
//      JWT the gateway never verified — gets 401 on the single-server
//      endpoint, and the token endpoint is never contacted.
//   3. The identity provider's answer maps to the status the caller sees:
//      the subject rejected → 401, the gateway's own client refused → 500,
//      the provider failing or unreachable → 503.
//   4. An upstream 401 drops the cached token and the exchange is redone,
//      once.
//   5. A `type: openapi` server exchanges the same way.
//   6. Throttling (429) and a request timeout (408) at the token endpoint
//      are the provider being unavailable (503), not the caller's token
//      being rejected.
//   7. Concurrent first requests from one caller share one exchange, and
//      its outcome; a failed exchange is not reused by the next request.
//   8. A rejection carrying a claims challenge (Conditional Access
//      step-up) reaches the caller in the 401's `WWW-Authenticate`.
//   9. An exchange slower than the server's `timeout_ms` is a 503 within
//      that timeout — on `initialize` and on a tool call, for `type: mcp`
//      and `type: openapi` alike — and the exchange still completes for
//      the requests that come after.
//  10. A re-exchange that fails after the upstream rejected the previous
//      token is recorded as a call that reached the upstream.
//
// Reference: Microsoft identity platform OAuth 2.0 On-Behalf-Of flow,
// <https://learn.microsoft.com/entra/identity-platform/v2-oauth2-on-behalf-of-flow>.

const SCOPE = "api://upstream-api/.default";
const CLIENT_ID = "gateway-client-id";
const CLIENT_SECRET = "gateway-client-secret";
const KEY_1 = "sk-obo-agent-1";
const KEY_2 = "sk-obo-agent-2";
const KEY_3 = "sk-obo-agent-3";
const hash = (key: string) => createHash("sha256").update(key).digest("hex");
const STEP_UP_CLAIMS = '{"access_token":{"capolids":{"essential":true,"values":["c1"]}}}';
// How long a `hang-` token endpoint takes, and the `timeout_ms` of the
// servers that use one.
const HANG_MS = 3000;
const SHORT_TIMEOUT_MS = 400;
const CREDENTIAL_REF = "obo";
const LOGSTORE = "obo-usage";

/** A mock Entra token endpoint: `/<behavior>/token`, counted per path. */
interface MockEntra {
  url: string;
  forms: Record<string, Record<string, string>[]>;
  hits(path: string): number;
  /** How many responses on `path` have been written in full. */
  answered(path: string): number;
  close(): Promise<void>;
}

async function startMockEntra(): Promise<MockEntra> {
  const forms: Record<string, Record<string, string>[]> = {};
  const answered: Record<string, number> = {};
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const path = (req.url ?? "").split("?")[0];
      const seen = (forms[path] ??= []);
      seen.push(Object.fromEntries(new URLSearchParams(raw)));
      const segment = path.split("/")[1] ?? "";
      // `slow-<behavior>` answers like `<behavior>`, late enough for
      // concurrent requests to overlap; `hang-<behavior>` later than any
      // short server timeout.
      const slow = segment.startsWith("slow-");
      const hang = segment.startsWith("hang-");
      const behavior = slow || hang ? segment.slice(5) : segment;
      const json = (status: number, body: unknown) =>
        setTimeout(
          () =>
            res
              .writeHead(status, { "content-type": "application/json" })
              .end(JSON.stringify(body), () => {
                answered[path] = (answered[path] ?? 0) + 1;
              }),
          hang ? HANG_MS : slow ? 500 : 0,
        );
      if (behavior.startsWith("mint-once") && seen.length > 1) {
        // Mints once, then is down.
        json(503, { error: "temporarily_unavailable" });
      } else if (behavior.startsWith("mint")) {
        json(200, {
          token_type: "Bearer",
          scope: SCOPE,
          expires_in: 3599,
          ext_expires_in: 3599,
          access_token: `${behavior}-${seen.length}`,
        });
      } else if (behavior === "reject") {
        json(400, {
          error: "invalid_grant",
          error_description: "AADSTS50013: Assertion failed signature validation.",
          error_codes: [50013],
        });
      } else if (behavior === "stepup") {
        json(400, {
          error: "invalid_grant",
          error_description: "AADSTS50076: multi-factor authentication required.",
          error_codes: [50076],
          suberror: "basic_action",
          claims: STEP_UP_CLAIMS,
        });
      } else if (behavior === "throttle") {
        json(429, { error: "invalid_request", error_description: "AADSTS90055: throttled." });
      } else if (behavior === "timeout") {
        json(408, { error: "invalid_request", error_description: "AADSTS: request timeout." });
      } else if (behavior === "fault") {
        json(401, {
          error: "invalid_client",
          error_description: "AADSTS7000215: Invalid client secret provided.",
        });
      } else {
        json(503, { error: "temporarily_unavailable" });
      }
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("no address");
  return {
    url: `http://127.0.0.1:${address.port}`,
    forms,
    hits: (path) => forms[path]?.length ?? 0,
    answered: (path) => answered[path] ?? 0,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

function itemSpec(): Record<string, unknown> {
  return {
    openapi: "3.0.0",
    info: { title: "obo-items", version: "1" },
    paths: {
      "/items/{id}": {
        get: {
          operationId: "getitem",
          parameters: [{ name: "id", in: "path", required: true, schema: { type: "string" } }],
          responses: { "200": { description: "ok" } },
        },
      },
    },
  };
}

function restSpec(): Record<string, unknown> {
  return {
    openapi: "3.0.0",
    info: { title: "obo-rest", version: "1" },
    paths: {
      "/models": {
        get: { operationId: "listmodels", responses: { "200": { description: "ok" } } },
      },
    },
  };
}

describe("oauth2_token_exchange (entra_obo) e2e", () => {
  let app: SpawnedApp | undefined;
  let idp: MockIdp | undefined;
  let entra: MockEntra | undefined;
  let upstream: McpUpstream | undefined;
  let retryUpstream: McpUpstream | undefined;
  let rest: OpenAiUpstream | undefined;
  let rejectingUpstream: McpUpstream | undefined;
  let items: RestUpstream | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;
  let jwt1 = "";
  let jwt2 = "";
  let jwt3 = "";

  const initialize = {
    jsonrpc: "2.0",
    id: 1,
    method: "initialize",
