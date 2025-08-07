import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  waitConfigPropagation,
  type McpUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: anonymous access to `/mcp` entries (AIBP-Cloud#1313) against a real
// gateway + etcd + two real MCP upstreams.
//
// The environment offers `docs` anonymously and the aggregated endpoint too;
// `kb` is registered but NOT offered. The bound principal deliberately holds
// a wildcard tool grant, which is what makes the interesting assertions
// meaningful: everything that keeps an anonymous caller away from `kb` comes
// from the anonymous configuration, not from the key.
//
// Pinned contract:
//   - a request with NO credential is served on a listed entry, as the bound
//     principal (its ACL, limits and attribution apply);
//   - the server list is a CEILING, not just an entry gate: the aggregated
//     endpoint hides `kb__*` and refuses to call it, even though the
//     principal's own grant is `*`;
//   - an unlisted-but-registered server is indistinguishable from an unknown
//     one (401, never 404);
//   - a credential that is offered and fails NEVER downgrades to anonymous,
//     and an empty credential header is an offered one;
//   - a valid credential keeps its own identity and wider reach on the same
//     entries.

const KEY_WILD = "sk-anon-e2e-wild";
const ANON_PRINCIPAL_SECRET = `sk-anon-e2e-principal-${randomUUID()}`;

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

type Credential = string | Record<string, string> | undefined;

interface RpcReply {
  status: number;
  json?: {
    result?: {
      serverInfo?: { name?: string };
      tools?: Array<{ name: string }>;
      content?: Array<{ type: string; text?: string }>;
      isError?: boolean;
    };
    error?: { code: number; message: string };
  };
}

describe("mcp anonymous access e2e", () => {
  let app: SpawnedApp | undefined;
  let docs: McpUpstream | undefined;
  let kb: McpUpstream | undefined;
  let etcdReachable = false;
  let seed: SeedClient;
  const settingsId = randomUUID();

  /**
   * POST a JSON-RPC body. A string `token` rides `Authorization: Bearer`, an
   * object is sent as the credential headers verbatim, and `undefined` means
   * no credential at all.
   */
  const post = async (
    path: string,
    token: Credential,
    body: unknown,
  ): Promise<RpcReply> => {
    const headers: Record<string, string> = {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
    };
    if (typeof token === "string") headers.authorization = `Bearer ${token}`;
    else if (token) Object.assign(headers, token);
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });
    const text = await res.text();
    let json: RpcReply["json"];
    try {
      json = text ? JSON.parse(text) : undefined;
    } catch {
      json = undefined;
    }
    return { status: res.status, json };
