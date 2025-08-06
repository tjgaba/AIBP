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

// E2E: entry-level URL rewriting (`proxy.url_rewrites`) against a real
// gateway + etcd + a real MCP upstream.
//
// Pinned contract:
//   - the first rule whose host and path conditions match rewrites it; the
//     request then flows through the normal endpoint (auth, ACL, quota) as
//     if the client had sent the rewritten path;
//   - the flagship scenario: a client keeping its legacy per-server MCP URL
//     (`/mcp-servers/{service}/mcp`) and ORIGINAL tool names works end to
//     end through the rewritten `/mcp/{server}` endpoint;
//   - rewriting is generic, not MCP-specific (any path → any endpoint);
//   - a miss leaves the request untouched (canonical paths keep working,
//     unmatched legacy shapes 404);
//   - the query string survives the rewrite.

const KEY = "sk-url-rewrite-e2e";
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

describe("url rewrite e2e: proxy.url_rewrites", () => {
  let app: SpawnedApp | undefined;
  let alpha: McpUpstream | undefined;
  let etcdReachable = false;

  const post = async (
    path: string,
    body: unknown,
  ): Promise<RpcReply> => {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
