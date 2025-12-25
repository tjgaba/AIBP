import { createHash, randomUUID } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startA2aUpstream,
  waitConfigPropagation,
  type A2aUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the `/a2a/{agent}` gateway endpoint against a real gateway + etcd + real
// upstream A2A agents. The A2A MVP (#717) deferred endpoint-level e2e; this is
// it, written around the two faults that made the endpoint unusable in
// practice.
//
// Pinned contract:
//   - every upstream call announces the agent's pinned wire version in
//     `A2A-Version`, on the card fetch as well as the JSON-RPC call (#911) —
//     without it an agent must read the call as 0.3 and reject a 1.0 body;
//   - a `0.3`-pinned agent is announced as 0.3, so the pin is what is sent
//     rather than a constant;
//   - an agent whose card is published under its own path prefix resolves, and
//     the catch-all 405 its platform returns at the origin is not mistaken for
//     the agent's answer (#913);
//   - the served card carries NO upstream address: the top-level `url` and
//     every `supportedInterfaces[].url` point back at the gateway, so a 1.0
//     caller (which reads its endpoint out of `supportedInterfaces`) cannot
//     route around the gateway;
//   - the upstream credential is presented by the gateway and never reaches
//     the caller; the caller's own key never reaches the upstream;
//   - per-agent ACL and unknown/disabled agents still gate the endpoint.

const KEY_ALLOWED = "sk-a2a-e2e-allowed";
const KEY_NO_AGENTS = "sk-a2a-e2e-no-agents";

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const messageSend = (id: string) => ({
  jsonrpc: "2.0",
  id,
  method: "message/send",
  params: {
    message: {
      role: "user",
      parts: [{ kind: "text", text: "invoice 42" }],
      messageId: "m-1",
    },
  },
});

describe("a2a gateway e2e: /a2a/{agent}", () => {
  let app: SpawnedApp | undefined;
  let rootHosted: A2aUpstream | undefined;
  let pathHosted: A2aUpstream | undefined;
  let multiLine: A2aUpstream | undefined;
  let etcdReachable = false;
  let seed: SeedClient;

  // The gate responses (401 / 403 / 404) are plain text, not JSON-RPC
  // envelopes, so the body is parsed opportunistically.
  const readBody = (text: string): Record<string, any> | undefined => {
    if (!text) return undefined;
    try {
      return JSON.parse(text) as Record<string, any>;
    } catch {
      return undefined;
    }
  };

  const call = async (path: string, token: string, body: unknown) => {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    return { status: res.status, raw: text, json: readBody(text) };
  };

  const fetchCard = async (agent: string, token: string) => {
    const res = await fetch(
      `${app!.proxyUrl}/a2a/${agent}/.well-known/agent-card.json`,
      { headers: { authorization: `Bearer ${token}` } },
    );
    const text = await res.text();
    return { status: res.status, raw: text, json: readBody(text) };
  };

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    rootHosted = await startA2aUpstream({
      cardMount: "origin",
      token: "upstream-secret-tok",
    });
    pathHosted = await startA2aUpstream({ cardMount: "path" });
    multiLine = await startA2aUpstream({ multiLineData: true });
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    await seed.update("a2a_agents", randomUUID(), {
      name: "invoices",
      url: rootHosted.url,
      protocol_version: "1.0",
      auth_type: "bearer",
      secret: "upstream-secret-tok",
      enabled: true,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "legacy",
      url: rootHosted.url,
      protocol_version: "0.3",
      auth_type: "bearer",
      secret: "upstream-secret-tok",
      enabled: true,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "tenant",
      url: pathHosted.url,
      protocol_version: "1.0",
      auth_type: "none",
      enabled: true,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "multiline",
      url: multiLine.url,
      protocol_version: "1.0",
      auth_type: "none",
      enabled: true,
    });
    await seed.update("a2a_agents", randomUUID(), {
      name: "retired",
      url: rootHosted.url,
      protocol_version: "1.0",
      auth_type: "none",
      enabled: false,
    });
