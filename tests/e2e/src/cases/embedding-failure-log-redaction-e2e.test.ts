import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: when the embedding call behind a semantic router or a semantic
// cache policy fails, its warning says why without repeating what the
// embedding upstream answered. The embedded text is the caller's prompt,
// and an upstream can quote it back — in an error message, or as a value
// whose wrong type makes the response undecodable.
//
// Two embedding upstreams, each quoting the request it received: an
// OpenAI-shaped one that answers 400 with the request in its message, and
// a Bedrock Titan one that answers 200 with the request where the vector
// belongs. Each backs one router (falling back to its default) and one
// cache policy (proceeding uncached), so the caller is served throughout
// and the warning is the only trace.

const CALLER_PLAINTEXT = "sk-embed-redaction-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const PROMPT_MARKER = "embedredactionpromptmarker";
const ROUTE_EXAMPLE = "embedredactionroutexample";

function quotingServer(respond: (raw: string) => { status: number; body: unknown }): Server {
  return createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const { status, body } = respond(raw);
      res.statusCode = status;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify(body));
    });
  });
}

async function listen(server: Server): Promise<number> {
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return port;
}

describe("embedding failure logs keep the upstream's echo of the prompt out", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let proxy: ProxyClient | undefined;
  const servers: Server[] = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-redaction",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "ok" },
            finish_reason: "stop",
          },
