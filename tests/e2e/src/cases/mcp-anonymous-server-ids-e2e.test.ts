import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  waitConfigPropagation,
  type McpUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the anonymous MCP allowlist may name its servers by resource id —
// `mcp_auth_settings.anonymous.server_ids` — instead of by name. The id
// form is authoritative for the whole allowlist (the `/mcp/{server}` entry
// gate AND the ceiling laid over the bound principal on the aggregated
// endpoint), resolves to whatever name each server currently carries, and
// admits nothing for an id that names no server.
//
// Driven against a real gateway + etcd + three real MCP upstreams, through
// the public `/mcp` surface only. Every case reconfigures the singleton
// settings row and waits for the new configuration to be observable, so
// they run in order.

const execFileP = promisify(execFile);

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const PRINCIPAL_SECRET = `sk-anon-ids-principal-${randomUUID()}`;
const SENTINEL = "sk-anon-ids-sentinel";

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

describe("mcp anonymous access: the allowlist may name servers by id", () => {
  let app: SpawnedApp | undefined;
  let docs: McpUpstream | undefined;
  let kb: McpUpstream | undefined;
  let roam: McpUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const settingsId = randomUUID();
  let principalId = "";
  const docsId = randomUUID();
  const kbId = randomUUID();
  const roamId = randomUUID();
  let roamUrl = "";

  /** POST a JSON-RPC body; `token` omitted means no credential at all. */
  const post = async (
    path: string,
    token: string | undefined,
    body: unknown,
  ): Promise<RpcReply> => {
    const headers: Record<string, string> = {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
    };
    if (token !== undefined) headers.authorization = `Bearer ${token}`;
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
  };

  const initialize = async (
    path: string,
    token: string | undefined,
  ): Promise<number> => {
    const init = await post(path, token, {
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-11-25",
        capabilities: {},
        clientInfo: { name: "mcp-anon-ids-e2e", version: "0.1" },
      },
    });
    if (init.status === 200) {
      await post(path, token, {
        jsonrpc: "2.0",
        method: "notifications/initialized",
      });
