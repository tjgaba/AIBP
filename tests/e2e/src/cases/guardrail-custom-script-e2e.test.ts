import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the `custom` guardrail runs an operator-supplied script inside the
// gateway. The point of the kind is that the adapter lives here rather than
// in a service the operator has to deploy, so this exercises the whole path
// against a real screening service with its own protocol: a real aibp
// binary loads the script from etcd, runs it in the embedded sandbox, and
// the script calls the service and maps its answer onto a verdict.
//
// Covered: block from the script's own decision, allow, the script reading
// a configured secret and the service seeing it on the wire, and
// fail-closed when the screening service is down.

const CALLER = "sk-custom-script-e2e-caller";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const RISKY_MARKER = "customscriptriskymarker";
const OUTAGE_MARKER = "customscriptoutagemarker";
const SCAN_KEY = "sk-screening-live-42";

interface ScreeningMock {
  baseUrl: string;
  requests: Array<{ apiKey: string | undefined; text: string }>;
  close(): Promise<void>;
}

// A screening service that speaks a shape no built-in kind understands:
// the verdict is nested under `outcome`, and it answers 503 for the
// outage marker.
async function startScreeningMock(): Promise<ScreeningMock> {
  const requests: ScreeningMock["requests"] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let text = "";
      try {
        const body = JSON.parse(raw);
        text = typeof body.text === "string" ? body.text : "";
      } catch {
        // leave default
      }
      requests.push({
        apiKey: req.headers["x-api-key"] as string | undefined,
        text,
      });

      if (text.includes(OUTAGE_MARKER)) {
        res.statusCode = 503;
        res.end("screening service unavailable");
        return;
      }
      if (req.headers["x-api-key"] !== SCAN_KEY) {
        res.statusCode = 401;
        res.end("bad key");
        return;
      }

      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          outcome: {
            deny: text.includes(RISKY_MARKER),
            rule: text.includes(RISKY_MARKER) ? "R-17" : null,
          },
        }),
      );
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (address === null || typeof address === "string") {
    throw new Error("screening mock did not bind a port");
  }
  return {
    baseUrl: `http://127.0.0.1:${address.port}`,
    requests,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}
