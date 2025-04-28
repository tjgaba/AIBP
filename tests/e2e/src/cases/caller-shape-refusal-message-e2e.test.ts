import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// A request whose shape a provider's bridge cannot translate — the legacy
// `functions` fields, a non-function tool, a tool result with no call
// before it — is refused with 400 `invalid_request_error` before anything
// is sent upstream. The message has to point at the request: one prefixed
// "invalid upstream configuration" sends the caller to the ProviderKey and
// Model, where there is nothing to fix.
//
// The refusals are raised while the upstream body is being built, so the
// upstream here only counts requests; every case asserts it saw none.
//
// The records name the refusal the same way the caller's envelope does: the
// access log's `error_class` (the same as the usage event's)
// is `invalid_request_error`, the class every other refusal of the caller's
// request records — not `invalid_config`, which points an operator at the
// target's configuration.

function field(line: string, name: string): string | undefined {
  const m = new RegExp(`(?:^|\\s)${name}=("(?:[^"\\\\]|\\\\.)*"|\\S+)`).exec(line);
  if (!m) return undefined;
  return m[1].startsWith('"') ? (JSON.parse(m[1]) as string) : m[1];
}

const CALLER_PLAINTEXT = "sk-caller-shape-refusal";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const WEATHER_FUNCTION = {
  name: "get_weather",
  parameters: { type: "object", properties: { city: { type: "string" } } },
};

function post(app: SpawnedApp, path: string, body: unknown): Promise<Response> {
  return fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "x-api-key": CALLER_PLAINTEXT,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

describe("a refused request shape is described as a request error", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  let upstreamHits = 0;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      upstreamHits += 1;
      req.resume();
      res.writeHead(500, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "upstream must not be reached" } }));
    });
    await new Promise<void>((resolve) => upstream!.listen(0, "127.0.0.1", resolve));
    const addr = upstream.address();
    if (addr === null || typeof addr === "string") throw new Error("no port");
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // The access log is an INFO line.
    app = await spawnApp({ logLevel: "info" });
    const seed = new SeedClient(etcd, app.etcdPrefix);
    const vertexPk = await seed.createProviderKey({
      display_name: "refusal-vertex-pk",
      provider: "google",
      adapter: "vertex",
      secret: JSON.stringify({
        access_token: "ya29.caller-shape-refusal",
        project: "proj-e2e",
        region: "us-central1",
      }),
      api_base: baseUrl,
    });
    await seed.createModel({
