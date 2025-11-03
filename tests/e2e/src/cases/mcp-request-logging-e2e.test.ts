import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type McpUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: what the DP logs for a `/mcp` request, against a real gateway + etcd
// + a real MCP upstream (official TypeScript SDK server). MCP tunnels every
// operation through one `POST /mcp`, so before #1181 the access line said
// only `method="POST" path="/mcp" status_code=200` — identical for a handshake, a
// tool call, and a `tools/list` the ACL had emptied.
//
// Pinned contract:
//   - the access line names the JSON-RPC method, the called tool, and (for
//     `tools/list`) the tool counts on both sides of ACL filtering;
//   - a `tools/list` emptied by the ACL warns once, naming WHICH of the two
//     misconfigurations it was: no grant at all, or a grant matching nothing;
//   - an upstream whose tools all survive warns not at all;
//   - none of this changes the response: an emptied list is still 200 with
//     `tools: []`.

const KEY_NO_GRANT = "sk-mcp-log-no-grant";
const KEY_NO_MATCH = "sk-mcp-log-no-match";
const KEY_GRANTED = "sk-mcp-log-granted";

const NO_GRANT_WARN =
  "mcp tools/list returned no tools: no MCP access policy or key-level grant applies to this caller";
const NO_MATCH_WARN =
  "mcp tools/list returned no tools: the caller's effective MCP access rules (allow, deny and anonymous allowlist) exclude every upstream tool";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

interface RpcReply {
  status: number;
  json?: {
    result?: { tools?: Array<{ name: string }> };
    error?: { code: number; message: string };
  };
}

describe("mcp request logging e2e: JSON-RPC method, tool counts, ACL warning", () => {
  let app: SpawnedApp | undefined;
  let alpha: McpUpstream | undefined;
  let etcdReachable = false;
  const keyIds: Record<string, string> = {};

  const post = async (token: string, body: unknown): Promise<RpcReply> => {
    const res = await fetch(`${app!.proxyUrl}/mcp`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify(body),
