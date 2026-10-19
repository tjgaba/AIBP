import { createHash, randomUUID } from "node:crypto";
import { request as httpRequest } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMcpUpstream,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type McpUpstream,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E for AIBP-Cloud#1719 as reworked by ticket-analysis#1051: which
// request headers — and which upstream RESPONSE headers — an export
// records is chosen per exporter, by the exporter resource's own
// `request_headers` / `upstream_response_headers` lists.
//
// Read back off real exports from a real `aibp` binary: two Aliyun-SLS
// exporters with different lists (one logstore each) and an OTLP one, so
// each exporter is seen to carry exactly its own names. The exporters run
// in the default metadata-only content mode: the recorded headers are
// attribution, not captured content.

const PLAINTEXT = "sk-usage-request-headers";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const STORE_A = "urh-store-a";
const STORE_B = "urh-store-b";
const MODEL = "urh-model";
const BROKEN_MODEL = "urh-broken";
const FLAKY_MODEL = "urh-flaky";
const ROUTE_PREFIX = "/urh-route";
const KEYED_ROUTE_PREFIX = "/urh-keyed-route";

type Headers = Record<string, string | string[]>;

describe("exporters record the request and upstream response headers they list", () => {
  let upstream: OpenAiUpstream | undefined;
  let broken: OpenAiUpstream | undefined;
  let flaky: OpenAiUpstream | undefined;
  let mcp: McpUpstream | undefined;
  let sls: MockSls | undefined;
  let otlp: MockOtlp | undefined;
  let app: SpawnedApp | undefined;
  let etcdReachable = false;

  // node:http rather than fetch: an array value goes out as separate header
  // lines, which is what a repeated header IS on the wire. fetch would fold
  // it into one line before the gateway ever saw it.
  function send(
    path: string,
    body: unknown,
    headers: Headers,
  ): Promise<{ status: number; requestId: string }> {
    const url = new URL(path, app!.proxyUrl);
    const payload = JSON.stringify(body);
    return new Promise((resolve, reject) => {
      const req = httpRequest(
        url,
        {
          method: "POST",
          headers: {
            authorization: `Bearer ${PLAINTEXT}`,
            "content-type": "application/json",
            "content-length": Buffer.byteLength(payload),
            ...headers,
          },
        },
        (res) => {
          res.resume();
          res.on("end", () =>
            resolve({
              status: res.statusCode ?? 0,
              requestId: String(res.headers["x-aibp-request-id"] ?? ""),
            }),
          );
        },
      );
      req.on("error", reject);
      req.end(payload);
    });
  }

  async function rowFor(
    store: string,
    requestId: string,
    what: string,
    pred: (l: Map<string, string>) => boolean = () => true,
  ): Promise<Map<string, string>> {
    expect(requestId, `${what}: response carries x-aibp-request-id`).toBeTruthy();
    return waitForSlsLog(sls!, store, (l) => l.get("request_id") === requestId && pred(l), what);
  }

  function map(row: Map<string, string>, field: string): Record<string, string> | undefined {
    const raw = row.get(field);
    return raw === undefined ? undefined : JSON.parse(raw);
  }

