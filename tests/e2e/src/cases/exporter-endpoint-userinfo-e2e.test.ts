import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: an exporter endpoint URL may carry userinfo, plain `http://`
// included. It is an opaque URL: the OTLP exporter reaches a receiver that
// requires the Basic credential written there, and an object_store exporter
// uploads with its provider's own signature.

const CALLER = "sk-exporter-endpoint-userinfo";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const MODEL = "endpoint-userinfo-model";
const OTLP_USER = "otlp-e2e";
const OTLP_PASS = "otlp-e2e-pw";
const CREDENTIAL_REF = "userinfo-s3";
const BUCKET = "userinfo-bucket";

interface Recorded {
  method: string;
  path: string;
  authorization: string[];
  body: string;
}

interface Receiver {
  port: number;
  seen: Recorded[];
  close(): Promise<void>;
}

/** Every `authorization` header line the request carried, in order. */
function authorizationLines(req: IncomingMessage): string[] {
  const out: string[] = [];
  for (let i = 0; i < req.rawHeaders.length; i += 2) {
    if (req.rawHeaders[i].toLowerCase() === "authorization") out.push(req.rawHeaders[i + 1]);
  }
  return out;
}

async function startReceiver(answer: (r: Recorded) => number): Promise<Receiver> {
  const seen: Recorded[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const r: Recorded = {
        method: req.method ?? "",
        path: decodeURIComponent((req.url ?? "").split("?")[0]),
        authorization: authorizationLines(req),
        body: Buffer.concat(chunks).toString("utf8"),
      };
      seen.push(r);
      res.statusCode = answer(r);
      if (res.statusCode === 200) res.setHeader("etag", '"e2e-etag"');
      res.end();
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    port,
    seen,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

async function waitFor<T>(probe: () => T | undefined, what: string): Promise<T> {
  const deadline = Date.now() + 20_000;
  for (;;) {
