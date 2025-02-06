import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { createServer as createNetServer } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an exporter's delivery error never carries the secrets it was
// configured with. The error text is what the gateway logs on every failed
// attempt and reports as the exporter's `last_error` in the managed-mode
// heartbeat, so a credential in it reaches the log pipeline and the console.
//
// One exporter's receiver rejects the export and echoes the credential
// header back in its error body. The other's endpoint URL carries
// `user:pass@`: a configured URL gets no special handling, so a transport
// failure names it exactly as configured.
const CALLER = "sk-exporter-error-redaction";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const USERINFO_USER = "otlp-e2e-user";
const USERINFO_PASS = "otlp-e2e-pass";
const HEADER_TOKEN = "otlp-e2e-header-token";

/** A port with nothing listening on it. */
async function closedPort(): Promise<number> {
  const srv = createNetServer();
  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const port = (srv.address() as { port: number }).port;
  await new Promise<void>((resolve) => srv.close(() => resolve()));
  return port;
}

describe("exporter delivery errors carry no configured credential", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let echoing: Server | undefined;
  let unreachablePort = 0;
  let etcdReachable = false;

  beforeAll(async () => {
