import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: every request answered on the proxy listener writes one access-log
// line, including the ones no dispatching handler answers — the model list,
// the A2A agent card, the OAuth discovery document, a path no route serves,
// and a method a known route does not serve. Health probes are the
// exception: they are the platform's traffic, not a client's.
// `observability.access_log: false` suppresses all of them.

const ACCESS_LINE = "proxy request completed";
const CALLER = "sk-access-log-unrouted";

interface Probe {
  label: string;
  method: string;
  path: string;
  auth: boolean;
  status: number;
}

const LOGGED: readonly Probe[] = [
  { label: "model list", method: "GET", path: "/v1/models", auth: true, status: 200 },
  {
    label: "agent card of an unknown agent",
    method: "GET",
    path: "/a2a/no-such-agent/.well-known/agent-card.json",
    auth: true,
    status: 404,
  },
  {
    label: "OAuth discovery, surface dormant",
    method: "GET",
    path: "/.well-known/oauth-protected-resource",
    auth: false,
    status: 404,
  },
  {
    label: "OAuth discovery for /mcp, surface dormant",
    method: "GET",
    path: "/.well-known/oauth-protected-resource/mcp",
    auth: false,
    status: 404,
  },
  { label: "unrouted path", method: "GET", path: "/v1/no-such-route", auth: true, status: 404 },
  { label: "unrouted path, no credential", method: "POST", path: "/nothing/here", auth: false, status: 404 },
  { label: "wrong method on chat", method: "GET", path: "/v1/chat/completions", auth: true, status: 405 },
  { label: "wrong method on files", method: "PUT", path: "/v1/files", auth: true, status: 405 },
  { label: "wrong method on realtime", method: "POST", path: "/v1/realtime", auth: false, status: 405 },
];

const PROBES: readonly Probe[] = [
