import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: an `otlp_http` or `object_store` exporter endpoint may be plain
// `http://` on any host, the way an intranet collector or MinIO is usually
// reached. The receivers here listen on 127.0.0.2, a host that is not one of
// the test-fixture names the endpoint pattern used to allow, so a gateway
// that still restricted the host would drop the exporter rows (etcd) or
// refuse the resources file (file mode) and nothing would be delivered.

const HOST = "127.0.0.2";
const CALLER = "sk-exporter-plain-http";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CALLER_ENV = "EXPORTER_PLAIN_HTTP_CALLER";
const MODEL = "plain-http-endpoint-model";
const CREDENTIAL_REF = "plain-http-s3";
const BUCKET = "plain-http-bucket";

interface Upload {
  method: string;
  path: string;
  body: string;
}

interface S3Receiver {
  port: number;
  seen: Upload[];
  close(): Promise<void>;
}

async function startS3Receiver(): Promise<S3Receiver> {
  const seen: Upload[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      seen.push({
        method: req.method ?? "",
        path: decodeURIComponent((req.url ?? "").split("?")[0]),
        body: Buffer.concat(chunks).toString("utf8"),
      });
      res.statusCode = 200;
      res.setHeader("etag", '"e2e-etag"');
      res.end();
    });
  });
  await new Promise<void>((resolve) => server.listen(0, HOST, resolve));
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("s3 receiver: no listen address");
  return {
    port: address.port,
    seen,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

async function waitFor<T>(probe: () => T | undefined, what: string): Promise<T> {
  const deadline = Date.now() + 20_000;
  for (;;) {
    const hit = probe();
    if (hit !== undefined) return hit;
    if (Date.now() >= deadline) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 100));
  }
}

async function chat(app: SpawnedApp): Promise<string> {
  const res = await fetch(`${app.proxyUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { authorization: `Bearer ${CALLER}`, "content-type": "application/json" },
    body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content: "hi" }] }),
  });
  await res.arrayBuffer();
  expect(res.status).toBe(200);
  const requestId = res.headers.get("x-aibp-request-id") ?? "";
  expect(requestId).not.toBe("");
  return requestId;
}

const spanOf = (otlp: MockOtlp, requestId: string) =>
  otlp.spans.find((s) => s.attributes["aibp.request_id"] === requestId);

