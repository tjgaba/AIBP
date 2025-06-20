import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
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

// E2E (#519 UV.3, e2e-able half): Bedrock guardrail credential
// isolation. Every ApplyGuardrail request is SigV4-signed, and the
// `Authorization: AWS4-HMAC-SHA256 Credential=<ACCESS_KEY_ID>/…` header
// is the wire-level equivalent of what AWS CloudTrail would report as
// the calling principal. A mock Bedrock endpoint records
// (guardrail id → signing key) per request, pinning:
//
//   1. Two guardrails with different static credentials sign with
//      EXACTLY their own key — no shared client/credential pool.
//   2. Rotating a guardrail's credentials takes effect (the client is
//      keyed by config, not cached forever).
//   3. Ambient AWS_* env credentials on the DP process NEVER appear on
//      the wire — the SDK's default credential chain must not bleed
//      into per-guardrail calls.
//
// What stays manual (the residual of UV.3): real-AWS semantics —
// assume-role/STS paths and actual IAM evaluation — which no mock can
// stand in for.

const CALLER_PLAINTEXT = "sk-bedrock-iso-caller-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const PROVIDER_SECRET = "sk-mock-bedrock-iso";

const KEY_A = "AKIDGUARDAAAAAAAAAA1";
const KEY_A2 = "AKIDGUARDAROTATED002";
const KEY_B = "AKIDGUARDBBBBBBBBBB1";
const AMBIENT_KEY = "AKIDAMBIENTLEAK00000";

interface BedrockCall {
  guardrailId: string;
  accessKey: string;
  region: string;
}

interface MockBedrock {
  url: string;
  calls: BedrockCall[];
  close(): Promise<void>;
}

// Minimal ApplyGuardrail receiver: extracts the guardrail id from the
// request path and the signing ACCESS_KEY_ID + region from the SigV4
// Authorization header, then answers `action: NONE` so the chain
// allows the request (we're testing who signed, not blocking).
async function startMockBedrock(): Promise<MockBedrock> {
  const calls: BedrockCall[] = [];
  const credRe =
    /^AWS4-HMAC-SHA256 Credential=([^/]+)\/\d{8}\/([^/]+)\/([^/]+)\/aws4_request/;
  const pathRe = /^\/guardrail\/([^/]+)\/version\/[^/]+\/apply$/;
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const pm = pathRe.exec(req.url ?? "");
      const am = credRe.exec(req.headers.authorization ?? "");
      if (pm && am) {
        calls.push({
          guardrailId: decodeURIComponent(pm[1]),
          accessKey: am[1],
          region: am[2],
        });
      }
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
