import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  decodedTextFor,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startMockSls,
  waitConfigPropagation,
  waitForToken,
  type McpUpstream,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the MCP mask write-back channel (AIBP-Cloud#1330), against a real
// DP + etcd + a real MCP upstream (official TypeScript SDK server) + the
// SLS mock as the SOC export target.
//
// Two DP instances share ONE upstream:
//   - appG: pii mask guardrail (hook both) + a full-content SLS exporter;
//   - appP: no guardrail, no exporter — the byte-for-byte baseline.
// The baseline lives in its own app so raw sensitive values never reach
// the SOC export legitimately; anything raw in SLS is therefore a leak.
//
// Pinned contract:
//   - request direction: the upstream receives the tool arguments with ONLY
//     the masked spans rewritten (byte-diff against the baseline app's
//     upstream request);
//   - response direction: the client receives the tool result with ONLY the
//     masked spans rewritten — full-body byte-diff — covering a text block,
//     an embedded resource's `resource.text` (the compile-log shape that
//     previously escaped scanning entirely), and `structuredContent` leaves;
//     the body still parses as JSON;
//   - rewrite never blocks: HTTP 200, no JSON-RPC error, no `isError`;
//   - the SOC export carries the POST-MASK content and the detector counts,
//     never the raw values;
//   - Chinese and English label forms both rewrite.

const KEY = "sk-mcp-writeback-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const FULL_LOGSTORE = "mcp-writeback-full";

/** SOC-searchable marker: rides the guarded request arguments only. */
const MARKER = "mcp-soc-probe-7f3a";

// Hard negatives: dot-separated numbers that are NOT version values.
const NEG = "Elapsed: 12.345s Memory: 4.2 GB 0.13um top.v:12:1 10.2.255.1";

// Request-side text (en + zh hits + negatives + the SOC marker).
const ARG_TEXT = `${MARKER} build version: 12.1 ${NEG} 工具版本：2022.4 完成`;
const ARG_MASKED = `${MARKER} build version: *** ${NEG} 工具版本：*** 完成`;

// Fixed `report` tool content (response side).
const SUMMARY = `阶段汇总 版本：2022.4 用时 12.345s`;
const LOG = `Compile OK version: 12.1\n${NEG}`;
const STRUCT_LOG = `config {"version": "12.1"} ok`;

interface RpcReply {
  status: number;
  body: string;
  json?: {
    result?: {
      content?: Array<{
        type: string;
        text?: string;
        resource?: { uri?: string; mimeType?: string; text?: string };
      }>;
      structuredContent?: Record<string, unknown>;
      isError?: boolean;
    };
    error?: { code: number; message: string };
  };
}

describe("mcp mask write-back e2e: /mcp", () => {
  let appG: SpawnedApp | undefined;
  let appP: SpawnedApp | undefined;
  let upstream: McpUpstream | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;

  const post = async (app: SpawnedApp, body: unknown): Promise<RpcReply> => {
    const res = await fetch(`${app.proxyUrl}/mcp`, {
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
    return { status: res.status, body: text, json };
  };

  /** Per-operation handshake; both apps serve the stateless endpoint. */
  const callTool = async (
    app: SpawnedApp,
    name: string,
    args: Record<string, unknown>,
  ): Promise<RpcReply> => {
    await post(app, {
      jsonrpc: "2.0",
