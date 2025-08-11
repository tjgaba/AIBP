import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `default_headers` vs `forward_client_headers` on an AWS Bedrock
// provider key.
//
// Every other face merges the two features into a `HeaderMap`, where the
// static entry wins the name and a forwarded value displaces it in a
// CREDENTIAL slot only. Bedrock cannot: its headers ride the AWS SDK's
// pre-signing interceptor, which is first-wins, so the precedence has to
// be settled before the list gets there — in `resolve_extra_headers`, a
// second implementation of the same rule and therefore a place the two
// can silently disagree. `forward-client-headers-e2e` covers the merge
// faces; this covers the flattened one.
//
// Titan embeddings are the cheapest real Bedrock round-trip: one
// SigV4-signed InvokeModel per input, against a mock endpoint that
// records what actually arrived.

const CALLER_PLAINTEXT = "sk-bedrock-hdr-prec-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const MODEL = "bedrock-hdr-prec-model";
// A credential slot the gateway does not itself read on `/v1/*`, so the
// caller's value is unambiguously the forwarded one and not an artifact
// of gateway authentication.
const CREDENTIAL_SLOT = "cookie";
const PLAIN_HEADER = "x-team";

interface Received {
  path: string;
  headers: Record<string, string>;
}

interface MockBedrock {
  baseUrl: string;
  received: Received[];
  close(): Promise<void>;
}

/** Answers Titan's embed shape and records every request's headers. */
async function startMockBedrock(): Promise<MockBedrock> {
  const received: Received[] = [];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    req.on("data", () => {});
    req.on("end", () => {
      received.push({
        path: (req.url ?? "/").split("?")[0],
        headers: Object.fromEntries(
          Object.entries(req.headers).map(([k, v]) => [
            k,
            Array.isArray(v) ? v.join(",") : (v ?? ""),
          ]),
        ),
      });
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ embedding: [0.1, 0.2], inputTextTokenCount: 4 }));
