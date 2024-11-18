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

// E2E: layered MCP access against a real gateway + etcd + two real MCP
// upstreams (official TypeScript SDK servers). Three layers of the same
// allow/deny shape intersect on the allow side and union on the deny side.
//
//   env policy      → allow [alpha__*, beta__*], deny [beta__reverse]
//   team T1 policy  → allow [beta__*]
//   team T2 policy  → allow [*]
//   key mcp_access  → the key's own layer; absent = no constraint
//
// Pinned contract:
//   - a key with no block of its own takes the policy layers unchanged;
//   - a team layer narrows the env layer and can never widen it, and
//     neither can a key layer;
//   - an empty allow list on any layer leaves the key nothing;
//   - a deny on any layer wins over every allow;
//   - with no layer present at all the grant is empty;
//   - tools/list hides what tools/call rejects (one ACL, two checkpoints);
//   - policy edits and deletes propagate through the etcd watch path.

const TEAM1 = "team-mcp-t1";
const TEAM2 = "team-mcp-t2";

const ENV_POLICY_ID = "11111111-1111-1111-1111-11111111aaaa";
const T1_POLICY_ID = "11111111-1111-1111-1111-11111111bbbb";
const T2_POLICY_ID = "11111111-1111-1111-1111-11111111cccc";

const KEY_NO_BLOCK = "sk-mcp-no-block";
const KEY_SCOPED = "sk-mcp-scoped";
const KEY_T1 = "sk-mcp-t1";
const KEY_T1_WIDE = "sk-mcp-t1-wide";
const KEY_T2 = "sk-mcp-t2";
const KEY_NARROW = "sk-mcp-t2-narrow";
const KEY_BLOCKED = "sk-mcp-blocked";
const KEY_STALE_MODE = "sk-mcp-stale-mode";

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

describe("mcp access policy e2e: env, team and key layers intersect", () => {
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
        clientInfo: { name: "mcp-acl-e2e", version: "0.1" },
      },
    });
    await post(token, { jsonrpc: "2.0", method: "notifications/initialized" });
    return init.status;
  };
