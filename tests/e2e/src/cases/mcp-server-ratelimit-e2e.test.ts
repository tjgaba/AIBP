import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  awaitWindowHeadroom,
  spawnApp,
  startMcpUpstream,
  waitConfigPropagation,
  type McpUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: per-(API key × MCP server) rate limiting against a real gateway +
// etcd + two real MCP upstreams (official TypeScript SDK servers).
//
// The key's `mcp_rate_limits` maps an MCP server name to that key's limits
// for it, so a runaway agent hammering one server cannot exhaust another's
// budget — nor another key's budget for the same server.
//
// Pinned contract:
//   - a key capped at rpm=2 on `alpha` gets 429 on its third alpha call
//     inside the window;
//   - `beta`, which the key sets no limit for, keeps serving;
//   - a second key with the identical alpha cap is unaffected by the first
//     key's burst (the counter is per key, not per server);
//   - a key with no `mcp_rate_limits` at all is never capped;
//   - `initialize` / `tools/list` keep answering while the cap is spent —
//     a client can always connect and enumerate.

const ALPHA_RPM = 2;

const KEY_CAPPED = "sk-mcp-rl-capped";
const KEY_CAPPED_TWIN = "sk-mcp-rl-capped-twin";
const KEY_UNCAPPED = "sk-mcp-rl-uncapped";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

interface RpcReply {
  status: number;
  json?: {
    result?: {
      tools?: Array<{ name: string }>;
      content?: Array<{ type: string; text?: string }>;
      isError?: boolean;
    };
    error?: { code: number; message: string };
  };
}

describe("mcp server rate limit e2e: per api key × mcp server", () => {
  let app: SpawnedApp | undefined;
  let alpha: McpUpstream | undefined;
  let beta: McpUpstream | undefined;
  let etcdReachable = false;
  let seed: SeedClient;

  const post = async (token: string, body: unknown): Promise<RpcReply> => {
    const res = await fetch(`${app!.proxyUrl}/mcp`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify(body),
    });
