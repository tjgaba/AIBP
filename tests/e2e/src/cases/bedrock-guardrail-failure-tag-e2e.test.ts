import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the failure tag a Bedrock guardrail records names the cause the way
// every other remote guardrail kind does.
//
// A non-429 4xx from ApplyGuardrail — a denied credential, a guardrail id
// that does not exist, a request AWS rejects — is something the operator
// has to fix, and other kinds tag it `<kind>_config_error`. Bedrock folded it
// into `bedrock_5xx`, the tag for a server-side or transport failure, so an
// alert on outages fired on a misconfiguration and a dashboard filtering on
// configuration errors never saw Bedrock's.

const CALLER = "sk-bedrock-failure-tag-e2e";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

/** guardrail id → the AWS error ApplyGuardrail answers it with. */
const FAILURES: Record<string, { status: number; type: string }> = {
  deniedgr0001: { status: 403, type: "AccessDeniedException" },
  invalidgr001: { status: 400, type: "ValidationException" },
  missinggr001: { status: 404, type: "ResourceNotFoundException" },
  brokengr0001: { status: 500, type: "InternalServerException" },
};

/** A guardrail whose role the mock STS refuses to let the gateway assume:
 * the call is never signed, so ApplyGuardrail is never reached. */
const DENIED_ROLE_GUARDRAIL = "deniedrole01";

async function startDenyingSts(): Promise<{ url: string; server: Server; calls: () => number }> {
  let calls = 0;
  const server = createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      calls += 1;
      res.writeHead(403, { "content-type": "text/xml" });
      res.end(
        '<ErrorResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><Error><Type>Sender</Type>' +
          "<Code>AccessDenied</Code><Message>refused by the mock</Message></Error>" +
          "<RequestId>req-sts</RequestId></ErrorResponse>",
      );
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return { url: `http://127.0.0.1:${addr.port}`, server, calls: () => calls };
}

async function startFailingBedrock(): Promise<{ url: string; server: Server }> {
  const server = createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      const id = /\/guardrail\/([^/]+)\//.exec(req.url ?? "")?.[1] ?? "";
      const failure = FAILURES[id] ?? { status: 500, type: "InternalServerException" };
      res.writeHead(failure.status, {
        "content-type": "application/json",
        "x-amzn-errortype": failure.type,
      });
      res.end(JSON.stringify({ message: `refused by the mock (${failure.type})` }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
