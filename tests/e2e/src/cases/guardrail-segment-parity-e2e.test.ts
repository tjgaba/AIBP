import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type McpUpstream,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (#1027): the local guardrail kinds (`keyword`, `pii`) judge the same
// slots their mask rewrites — one string value at a time, with object keys as
// slots of their own — so `block`, a monitor-mode `would_mask`, and an
// enforced `mask` cannot disagree about a request.
//
// Pinned contract, against a real gateway + etcd + real upstreams:
//   - /mcp: a rule anchored to a whole value (`^\d{4}$`) blocks on the tool
//     arguments and on the tool result, for both kinds;
//   - /mcp: a monitor-mode mask rule reports `would_mask` counts equal to the
//     counts the same rule masks when enforced, in both directions;
//   - /mcp: a pii mask rule that matches an argument KEY or a JSON number
//     blocks — neither has a rewrite channel, and forwarding it would
//     defeat the rule; block rules see numbers in arguments and results;
//   - chat: an anchored block rule matching ONE message of a multi-turn
//     request blocks;
//   - chat `tool_calls` and responses `function_call` arguments: the rule
//     that masks an argument value, set to block, blocks on that same value.

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const PIN = "^\\d{4}$";

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "segment-parity-events";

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

interface MonitorHit {
  action: string;
  hook: string;
  guardrail_name: string;
  counts?: Record<string, number>;
}

describe("guardrail segment parity e2e: /mcp", () => {
  const KEY = "sk-segment-parity-mcp";
  let app: SpawnedApp | undefined;
  let upstream: McpUpstream | undefined;
  let sls: MockSls | undefined;
  let etcdReachable = false;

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

  const callTool = async (
    name: string,
    args: Record<string, unknown>,
  ): Promise<RpcReply> => {
    await post({
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
      params: {
        protocolVersion: "2025-11-25",
        capabilities: {},
        clientInfo: { name: "segment-parity-e2e", version: "0.1" },
      },
    });
    return post({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name, arguments: args },
    });
  };

  /** The exported usage event of the one tool call routed to `server`. */
  const eventFor = (server: string) =>
    waitForSlsLog(
      sls!,
      LOGSTORE,
      (log) => log.get("mcp_server_name") === server,
      `usage event for mcp server ${server}`,
    );

  const countsOf = (raw: string | undefined): Record<string, number> =>
    raw ? (JSON.parse(raw) as Record<string, number>) : {};

  const wouldMask = (raw: string | undefined, hook: string): Record<string, number> => {
    const hits = raw ? (JSON.parse(raw) as MonitorHit[]) : [];
    const hit = hits.find((h) => h.action === "would_mask" && h.hook === hook);
    return hit?.counts ?? {};
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startMcpUpstream("t", { structuredTool: true, numericTool: true });
    sls = await startMockSls();
    app = await spawnApp({
      extraEnv: {
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_ID`]: "mock-akid",
        [`SLS_CRED_${CREDENTIAL_REF.toUpperCase()}_AK_SECRET`]: "mock-secret",
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createObservabilityExporter({
      name: "sls-segment-parity",
      enabled: true,
      kind: "aliyun_sls",
      endpoint: sls.url,
      project: SLS_PROJECT,
      logstore: LOGSTORE,
      credential_ref: CREDENTIAL_REF,
      content_mode: "metadata_only",
    });

    // One MCP server per guardrail, all pointing at the same upstream, so
    // each rule governs exactly the calls routed to its own server.
    const pinPattern = (action: string) => [{ name: "pin", regex: PIN, action }];
    const guarded: Array<[string, Record<string, unknown>]> = [
