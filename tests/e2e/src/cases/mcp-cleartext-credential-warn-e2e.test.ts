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

// E2E: a credentialed MCP upstream reached over cleartext http logs one
// warning — and exactly one, deduped across requests, because the gateway
// is rebuilt from the snapshot per request. The warning never rejects:
// plain-http upstreams inside a private network are a lawful deployment,
// so calls keep working (#879).

const KEY = "sk-cleartext-warn-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const WARN_MARK = "sent over cleartext http";

describe("mcp cleartext credential warning e2e", () => {
  let app: SpawnedApp | undefined;
  let upstream: McpUpstream | undefined;
  let etcdReachable = false;

  const initialize = async (): Promise<number> => {
    const res = await fetch(`${app!.proxyUrl}/mcp`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${KEY}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: {
          protocolVersion: "2025-11-25",
          capabilities: {},
          clientInfo: { name: "cleartext-warn-e2e", version: "0.1" },
        },
      }),
    });
    return res.status;
  };

  const warnCount = (): number =>
    app!.output().split(WARN_MARK).length - 1;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
