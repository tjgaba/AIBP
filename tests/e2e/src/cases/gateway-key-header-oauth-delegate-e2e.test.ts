import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startOpenAiUpstream,
  waitConfigPropagation,
  type McpUpstream,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the dedicated gateway-credential header `x-aibp-api-key`, and the
// `oauth_delegate` MCP upstream auth type it makes possible.
//
// A caller that needs both a gateway credential and its own credential
// for an upstream — an MCP server behind its own OAuth — cannot put both
// in `Authorization`. With `x-aibp-api-key` present the gateway reads
// only that header for its own authentication, and `Authorization` is
// left to the caller. Pinned journeys:
//
//   1. On an LLM endpoint and on /mcp, `x-aibp-api-key` authenticates
//      the request whatever `Authorization` carries; a wrong or empty one
//      is refused even beside a valid `Authorization` (no fall-through);
//      and the header never reaches an upstream.
//   2. An `oauth_delegate` server (`type: mcp` and `type: openapi`)
//      receives the caller's `Authorization` unchanged when the caller
//      authenticated with `x-aibp-api-key`, and nothing when that
//      `Authorization` WAS the gateway credential.
//   3. A `gateway_key` passthrough route that forwards the caller's
//      credentials relays `Authorization` when the gateway key came in its
//      own header.

const CALLER_KEY = "sk-gateway-key-header-e2e";
const CALLER_HASH = createHash("sha256").update(CALLER_KEY).digest("hex");
const NARROW_KEY = "sk-gateway-key-header-narrow";
const USER_TOKEN = "Bearer upstream-user-token-123";
const MODEL = "gw-key-header-model";
const ROUTE_PREFIX = "/passthrough/gw-key-header";

function systemServerSpec(): Record<string, unknown> {
  return {
    openapi: "3.0.0",
    info: { title: "delegate-rest", version: "1" },
    paths: {
      "/models": {
        get: {
          operationId: "listmodels",
          responses: { "200": { description: "ok" } },
        },
      },
    },
  };
}

describe("x-aibp-api-key + oauth_delegate e2e", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let mcpUpstream: McpUpstream | undefined;
  let otherUpstream: McpUpstream | undefined;
  let etcdReachable = false;

  const chat = (headers: Record<string, string>): Promise<Response> =>
    fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", ...headers },
      body: JSON.stringify({
        model: MODEL,
        messages: [{ role: "user", content: "probe" }],
      }),
    });

