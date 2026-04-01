import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startRestUpstream,
  waitConfigPropagation,
  type RestUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an OpenAPI-backed MCP server (`type: openapi`) against a real gateway
// + etcd + a real (fake-ERP) REST upstream. No MCP upstream exists — the
// gateway generates the tools from the registered OpenAPI document and
// executes tool calls as plain HTTP requests.
//
// Pinned contract (the issue's acceptance criteria at the binary level):
//   - `tools/list` exposes one namespaced tool per spec operation, with the
//     input schema generated from the spec (params + `body` property);
//   - `tools/call` performs the REST request: path substitution, query
//     serialization, JSON body, and the gateway-held bearer credential the
//     agent never sees;
//   - a non-2xx REST response surfaces as a tool-level `isError` result with
//     the status and body;
//   - the per-tool ACL governs generated tools exactly like real MCP tools:
//     a key scoped to one tool neither lists nor calls the others.

const KEY_FULL = "sk-mcp-openapi-full";
const KEY_SCOPED = "sk-mcp-openapi-scoped";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

interface ToolDef {
  name: string;
  description?: string;
  inputSchema?: {
    type?: string;
    properties?: Record<string, { type?: string; description?: string }>;
    required?: string[];
  };
}

interface RpcReply {
  status: number;
  json?: {
    result?: {
      tools?: ToolDef[];
      content?: Array<{ type: string; text?: string }>;
      isError?: boolean;
    };
    error?: { code: number; message: string };
  };
}

describe("mcp openapi e2e: REST API exposed as MCP tools", () => {
  let app: SpawnedApp | undefined;
  let erp: RestUpstream | undefined;
  let etcdReachable = false;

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
