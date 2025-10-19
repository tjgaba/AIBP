import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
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

// E2E: a key or a policy may point at an MCP server by resource id
// instead of by name — `mcp_access.allow_ids` / `deny_ids`,
// `mcp_policies.allow_ids` / `deny_ids`, and `mcp_rate_limits_by_id`.
// The id form is authoritative for the side it shadows, resolves to
// whatever name the server currently carries, and matches nothing for an
// id that names no server.
//
// Driven against a real gateway + etcd + two real MCP upstreams (official
// TypeScript SDK servers), through the public `/mcp` surface only.

const execFileP = promisify(execFile);

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const KEYS = {
  byId: "sk-mcp-ids-by-id",
  wildcardTool: "sk-mcp-ids-wildcard-tool",
  conflict: "sk-mcp-ids-conflict",
  emptyIds: "sk-mcp-ids-empty",
  partial: "sk-mcp-ids-partial",
  unresolvedOnly: "sk-mcp-ids-unresolved-only",
  denyIds: "sk-mcp-ids-deny",
  envPolicy: "sk-mcp-ids-env-policy",
  rename: "sk-mcp-ids-rename",
  capped: "sk-mcp-ids-capped",
  cappedRename: "sk-mcp-ids-capped-rename",
  sentinel: "sk-mcp-ids-sentinel",
};

const CAP_RPM = 2;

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

describe("mcp server reference ids: grants follow the server id, not its name", () => {
  let app: SpawnedApp | undefined;
  let alpha: McpUpstream | undefined;
  let beta: McpUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let alphaId = "";
  let renameId = "";
  let renameUrl = "";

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
    const text = await res.text();
    let json: RpcReply["json"];
    try {
      json = text ? JSON.parse(text) : undefined;
    } catch {
      json = undefined;
    }
    return { status: res.status, json };
  };

  /** Spec-faithful per-operation handshake (the endpoint is stateless). */
  const initialize = async (token: string): Promise<number> => {
    const init = await post(token, {
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-11-25",
        capabilities: {},
        clientInfo: { name: "mcp-server-ids-e2e", version: "0.1" },
      },
    });
    await post(token, { jsonrpc: "2.0", method: "notifications/initialized" });
    return init.status;
  };

  const listToolNames = async (token: string): Promise<string[]> => {
    const status = await initialize(token);
    if (status !== 200) return [];
    const r = await post(token, {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/list",
      params: {},
