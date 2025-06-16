import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: Aliyun's RPC API reports quota throttling (Code 588 EXCEED_QUOTA)
// and its own request timeout (Code 581 TIMEOUT) as HTTP 200 with the code
// in the body — never as HTTP 429 or a dropped connection. Both Aliyun
// guardrail kinds must file those under the same bypass reasons an HTTP 429
// or an elapsed `timeout_ms` gets, so an operator filtering on
// `aliyun_throttled` sees the throttling instead of a generic `aliyun_5xx`.
//
// Error-code tables: MultiModalGuard
// https://help.aliyun.com/zh/document_detail/2937221.html and
// TextModerationPlus https://help.aliyun.com/zh/document_detail/2671445.html.

const KEY = "sk-aliyun-body-code-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const LOGSTORE = "aliyun-body-code";

const QUOTA_MARKER = "bodycode588marker";
const TIMEOUT_MARKER = "bodycode581marker";

/**
 * green-cip stand-in serving both actions: HTTP 200 always, with the body
 * `Code` picked by a marker in the scanned content.
 */
async function startAliyunMock(): Promise<{ baseUrl: string; close(): Promise<void> }> {
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      let content = "";
      try {
        const sp = JSON.parse(new URLSearchParams(raw).get("ServiceParameters") ?? "{}");
        content = typeof sp.content === "string" ? sp.content : "";
      } catch {
        // leave default
      }
      const code = content.includes(QUOTA_MARKER)
        ? 588
        : content.includes(TIMEOUT_MARKER)
          ? 581
          : 200;
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.setHeader("x-acs-request-id", `ALIYUN-${code}`);
      res.end(
        JSON.stringify(
          code === 200
            ? {
                Code: 200,
                Message: "OK",
