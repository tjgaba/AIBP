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

// E2E: the scoped single-server MCP endpoint `/mcp/{server}` against a real
// gateway + etcd + two real MCP upstreams (official TypeScript SDK servers).
//
// Pinned contract:
//   - `initialize` reports the scoped server's registered name;
//   - `tools/list` returns the upstream's ORIGINAL tool names (no `server__`
//     prefix), filtered by the caller's ACL evaluated in namespaced form;
//   - `tools/call` accepts both the bare and the namespaced spelling; the
//     path — not the tool name — picks the server, so the same bare name
//     reaches different servers on different URLs;
//   - a foreign `other__` prefix stays pinned to the path's server;
//   - unknown and disabled servers are 404 (no fallback to the aggregate);
//   - the aggregated `/mcp` surface is unchanged (still namespaced).

const KEY_WILD = "sk-scoped-wild";
const KEY_ALPHA_ECHO = "sk-scoped-alpha-echo";
const KEY_BETA_ONLY = "sk-scoped-beta-only";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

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

describe("mcp scoped endpoint e2e: /mcp/{server}", () => {
  let app: SpawnedApp | undefined;
  let alpha: McpUpstream | undefined;
  let beta: McpUpstream | undefined;
  let etcdReachable = false;
  let seed: SeedClient;

  const post = async (
    path: string,
    token: string,
    body: unknown,
  ): Promise<RpcReply> => {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify(body),
