import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// L2 mock e2e (AIBP-Cloud#687): a dashboard-configured `aliyun_sls`
// exporter makes the real DP deliver request events to SLS over a signed
// PutLogs call. We stand up a mock SLS receiver, register the exporter, drive
// one chat, and assert the DP POSTed a correctly-shaped, signed lz4-protobuf
// PutLogs to the configured logstore.
//
// Scope boundary (deliberate): the mock cannot validate the SLS signature or
// decode the lz4+protobuf body, so this test pins the WIRING and wire SHAPE —
// path, the SLS headers, the lz4 framing, and that the Authorization carries
// the AccessKey the DP resolved from its environment (proving the
// credential_ref → env path, not a key on the kine config). The body's field
// mapping is covered by the Rust round-trip unit test (`sink::sls::tests`),
// and that a real Aliyun endpoint actually accepts the signed request is
// validated by the control-plane full-chain e2e (api7/AIBP-Cloud), not in
// this repo.

const CALLER_PLAINTEXT = "sk-sls-exporter-caller-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-sls-exporter";

// The exporter's credential_ref; the DP resolves it from the env vars the
// harness injects (SLS_CRED_<REF>_AK_{ID,SECRET}, ref upper-cased).
const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const SLS_LOGSTORE = "request-events";
const PUTLOGS_PATH = `/logstores/${SLS_LOGSTORE}/shards/lb`;

interface CapturedPutLogs {
  method: string;
  path: string;
  headers: IncomingMessage["headers"];
  bodyLen: number;
}

interface MockSls {
  /** Base URL the exporter points at (no `<project>.` prefix; sink uses it verbatim). */
  url: string;
  requests: CapturedPutLogs[];
  close(): Promise<void>;
}

async function startMockSls(): Promise<MockSls> {
  const requests: CapturedPutLogs[] = [];
  const server: Server = createServer((req, res) => {
    // Only the byte count matters here (lz4+protobuf decoding lives in the
    // Rust round-trip test), so accumulate length instead of the bytes.
    let bodyLen = 0;
    req.on("data", (c: Buffer) => {
      bodyLen += c.length;
    });
    req.on("end", () => {
      requests.push({
        method: req.method ?? "",
        path: (req.url ?? "").split("?")[0],
        headers: req.headers,
        bodyLen,
      });
      // SLS PutLogs returns 200 with an empty body on success.
      res.statusCode = 200;
      res.end();
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

