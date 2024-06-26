import { createHash, randomUUID } from "node:crypto";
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

// E2E: guardrails over the MCP gateway, against a real gateway + etcd + two
// real MCP upstreams (official TypeScript SDK servers).
//
// Pinned contract:
//   - a policy rejection is a TOOL-EXECUTION error (`result.isError`), never a
//     JSON-RPC protocol error, so the calling agent reads it as tool output;
//   - `structuredContent` is scanned, not just the text content blocks — the
//     gateway relays that field to the client verbatim, so a tool that returns
//     clean prose plus a sensitive structured payload must not slip through;
//   - an `mcp_server`-scoped attachment governs only the tool calls routed to
//     that server, the dimension no model scope can express for MCP.

const KEY = "sk-mcp-guardrail-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

/** Distinct patterns so the three guardrails can coexist in one env. */
const ALPHA_ONLY_PATTERN = "poison-alpha-only";
const EVERYWHERE_PATTERN = "blocked-everywhere";
const STRUCTURED_PATTERN = "classified-payload";

interface RpcReply {
  status: number;
  json?: {
    result?: {
      content?: Array<{ type: string; text?: string }>;
      structuredContent?: Record<string, unknown>;
      isError?: boolean;
    };
    error?: { code: number; message: string };
  };
}

describe("mcp guardrails e2e: /mcp", () => {
  let app: SpawnedApp | undefined;
  let alpha: McpUpstream | undefined;
  let beta: McpUpstream | undefined;
  let etcdReachable = false;
  let seed: SeedClient;

  const post = async (body: unknown): Promise<RpcReply> => {
    const res = await fetch(`${app!.proxyUrl}/mcp`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${KEY}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    let json: RpcReply["json"];
    try {
      json = text ? (JSON.parse(text) as RpcReply["json"]) : undefined;
    } catch {
      json = undefined;
    }
    return { status: res.status, json };
  };

  /** Spec-faithful per-operation handshake (the endpoint is stateless). */
  const callTool = async (name: string, text: string): Promise<RpcReply> => {
    await post({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
