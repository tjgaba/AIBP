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
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { metricDelta, scrapeMetrics } from "../harness/metrics.js";

// #585: an `object_store` exporter for provider `gcs` honours `endpoint`, as
// the `s3` and `azure_blob` providers already did. It used to be ignored, so
// the upload went to Google's native host whatever the exporter said — an
// emulator or private base URL could only be reached through a
// `gcs_base_url` inside the service-account JSON.
//
// The service account here deliberately carries NO `gcs_base_url` (and
// disables OAuth, as an emulator account does), so the only thing that can
// send the upload to the local receiver is the exporter's own `endpoint`.

const CALLER_PLAINTEXT = "sk-objstore-gcs-endpoint-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const MODEL = "objstore-gcs-endpoint-model";
const BUCKET = "aibp-gcs-endpoint";
const PREFIX = "gcs-endpoint-e2e";
const CREDENTIAL_REF = "gcs-emulator";
const SERVICE_ACCOUNT = JSON.stringify({
  disable_oauth: true,
  client_email: "emulator@example.iam.gserviceaccount.com",
  private_key_id: "",
  private_key: "",
});

interface Upload {
  method: string;
  path: string;
  body: Buffer;
}

interface GcsReceiver {
  url: string;
  uploads: Upload[];
  close(): Promise<void>;
}

/**
 * Records every Cloud Storage XML-API object upload and answers it with
 * `status`: 200 accepts it; anything else rejects it the way a server
 * without the XML upload API does.
 */
async function startGcsReceiver(status = 200): Promise<GcsReceiver> {
  const uploads: Upload[] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      uploads.push({
        method: req.method ?? "",
        path: decodeURIComponent((req.url ?? "").split("?")[0]),
        body: Buffer.concat(chunks),
      });
      res.statusCode = status;
      if (status === 200) {
        res.setHeader("etag", '"e2e-etag"');
        res.end();
      } else {
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ error: { code: status, message: "invalid uploadType" } }));
      }
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${port}`,
    uploads,
    async close() {
      await new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve())),
      );
    },
  };
}

describe("object_store exporter for gcs honours endpoint (#585)", () => {
  let etcdReachable = false;
  let upstream: OpenAiUpstream | undefined;
  let gcs: GcsReceiver | undefined;
  let rejecting: GcsReceiver | undefined;
  let app: SpawnedApp | undefined;
  let rejectingApp: SpawnedApp | undefined;

