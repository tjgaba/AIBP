import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  agentClaims,
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockIdp,
  waitConfigPropagation,
  waitForLogLine,
  type MockIdp,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a request refused for authentication writes its access-log line.
//
// An operator auditing who hit the gateway with a bad credential reads the
// access log, so every denial shape — no credential, an unknown key, a
// disabled or expired key, a rejected JWT — is one line there, on every
// proxy surface (a JWT short of a required scope is a 403, the rest 401),
// carrying the status the caller saw and never the
// credential itself. `observability.access_log: false` suppresses these
// lines like every other.

const ACCESS_LINE = "proxy request completed";
const VALID = "sk-auth-denial-valid";
const DISABLED = "sk-auth-denial-disabled";
const EXPIRED = "sk-auth-denial-expired";
const UNKNOWN = "sk-auth-denial-unknown-0123456789";

const sha = (s: string) => createHash("sha256").update(s).digest("hex");

// Every proxy surface that authenticates through the gateway key.
const SURFACES: ReadonlyArray<{ method: string; path: string }> = [
  { method: "POST", path: "/v1/chat/completions" },
  { method: "POST", path: "/v1/completions" },
  { method: "POST", path: "/v1/messages" },
  { method: "POST", path: "/v1/messages/count_tokens" },
  { method: "POST", path: "/v1/responses" },
  { method: "POST", path: "/v1/embeddings" },
  { method: "POST", path: "/v1/rerank" },
  { method: "POST", path: "/v1/images/generations" },
  { method: "POST", path: "/v1/audio/speech" },
  { method: "POST", path: "/v1/videos" },
  { method: "GET", path: "/v1/models" },
  { method: "GET", path: "/v1/files" },
  { method: "GET", path: "/v1/batches/batch_x" },
  { method: "POST", path: "/mcp" },
  { method: "POST", path: "/a2a/some-agent" },
];

interface Sent {
  method: string;
  path: string;
  id: string;
  status: number;
  secret?: string;
  label: string;
}

async function send(
  app: SpawnedApp,
  method: string,
  path: string,
  headers: Record<string, string>,
): Promise<{ status: number; id: string }> {
  const res = await fetch(`${app.proxyUrl}${path}`, {
    method,
    headers: { ...headers, "content-type": "application/json" },
    body: method === "GET" ? undefined : "{}",
  });
  await res.text();
  return { status: res.status, id: res.headers.get("x-aibp-request-id") ?? "" };
}
