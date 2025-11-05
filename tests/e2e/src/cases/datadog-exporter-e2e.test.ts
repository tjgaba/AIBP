import { createHash } from "node:crypto";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { gunzipSync } from "node:zlib";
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

// L2 mock e2e (api7/ai-gateway#57, AIBP-Cloud#688): a dashboard-configured
// `datadog` exporter makes the real DP deliver request events to Datadog's
// native Logs HTTP intake over a gzip JSON-array POST. We stand up a mock
// Datadog intake (the SLS suite's in-test-receiver pattern), register the
// exporter, drive one chat, and assert the DP POSTed a correctly-shaped,
// API-key-bearing request to `/api/v2/logs`.
//
// Scope boundary (deliberate), mirroring the SLS L2 test: this pins the
// WIRING and the on-the-wire SHAPE the intake observes — the path, the
// `Content-Encoding: gzip` framing, that the `DD-API-KEY` header carries the
// key the DP resolved from its environment (proving the credential_ref → env
// path, not a key on the kine config), and that the gunzipped JSON-array body
// carries the Datadog reserved attributes + the OTel GenAI semconv token
// fields. The full field-mapping matrix is covered by the Rust round-trip unit
// tests (`sink::datadog::tests`); that a real Datadog site accepts the request
// is validated by the control-plane full-chain e2e (api7/AIBP-Cloud), not here.
//
// The harness binds the in-test mock to a free loopback port and points `site`
// at `127.0.0.1:<port>`, exactly as the SLS / OTLP mock-edge tests point their
// endpoint at `http://127.0.0.1:<port>`. The `datadog` `site` validator admits
// a loopback host with an optional `:port` via the same `(:[0-9]+)?` regex
// group as the SLS / OTLP bypasses (api7/ai-gateway#548, fixed in this PR), so
// the Admin API accepts it.

const CALLER_PLAINTEXT = "sk-datadog-exporter-caller-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-datadog-exporter";

// The exporter's credential_ref; the DP resolves it from the env var the
// harness injects (DD_CRED_<REF>_API_KEY, ref upper-cased, non-alnum → `_`).
const CREDENTIAL_REF = "e2e";
// The mock accepts any key — this is the test key the DP must surface in the
// DD-API-KEY header (and NOWHERE else). Not a real Datadog credential.
const DD_API_KEY = "dd-e2e-test-key-7f3a2b";

const DD_SERVICE = "aibp-e2e";
const DD_TAGS = ["team:platform", "tier:e2e"];
const INTAKE_PATH = "/api/v2/logs";

// Unique tokens planted in the request + the mock upstream response, so the
// content-capture assertion can prove which made it into the log body. The DP
// captures the prompt (request body, carrying PROMPT_TOKEN) and the assembled
// response (assistant content, carrying RESPONSE_TOKEN) only under
// `content_mode = full`.
const PROMPT_TOKEN = "dd-prompt-tok-9f3a2b";
const RESPONSE_TOKEN = "dd-response-tok-7c1d8e";

interface CapturedLog {
  method: string;
  path: string;
  headers: IncomingMessage["headers"];
  /** The gunzipped, JSON-parsed log objects (the intake body is a JSON array). */
  logs: unknown[];
  /** The raw decompressed body text, for substring (content-leak) assertions. */
  bodyText: string;
}

interface MockDatadog {
  /** `host:port` the exporter's `site` points at (the sink builds `http://<site>/api/v2/logs`). */
  site: string;
  requests: CapturedLog[];
  close(): Promise<void>;
}

/** Stand up a mock Datadog Logs intake on a free loopback port. */
async function startMockDatadog(): Promise<MockDatadog> {
  const requests: CapturedLog[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "").split("?")[0];
      if (req.method === "POST" && path === INTAKE_PATH) {
        const compressed = Buffer.concat(chunks);
        // The intake advertises `Content-Encoding: gzip`; gunzip before parse.
        // If the body isn't valid gzip JSON the capture stays empty and the
        // poll below times out — a loud failure, never a false green.
        let logs: unknown[] = [];
        let bodyText = "";
        try {
          bodyText = gunzipSync(compressed).toString("utf8");
          const parsed: unknown = JSON.parse(bodyText);
          if (Array.isArray(parsed)) logs = parsed;
        } catch {
          // leave logs empty / bodyText as-is — the assertion side will fail
          // visibly rather than silently pass.
        }
        requests.push({
          method: req.method ?? "",
          path,
          headers: req.headers,
          logs,
          bodyText,
        });
      }
