import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the Aliyun guardrail must preserve the upstream call's own
// diagnostics and make them joinable to the gateway request the caller
// holds (AIBP-Cloud#1060).
//
// The contract under test is a triage journey, not a field: a caller gets a
// 422 plus an `x-aibp-request-id`, hands that id to an operator, and the
// operator must be able to reach the matching record in the Aliyun console.
// That only works if ONE log line carries both ids — so these tests assert
// co-location on a single line, not the mere presence of each.
//
// Separate from `guardrail-aliyun-e2e.test.ts` because it needs the DP at
// `RUST_LOG=info` (a block logs at info; the shared harness default is warn).
//
// Kept as an E2E rather than a unit test because the correlation is produced
// by the request-scoped tracing span in aibp-proxy, while the Aliyun id is
// produced in aibp-guardrails: only a real binary serving a real request
// exercises the seam between them. The streaming case additionally covers
// the SSE generator, which hyper polls after the middleware has returned.

const CALLER_PLAINTEXT = "sk-aliyun-reqid-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const RISKY_MARKER = "aliyunreqidmarker";

// Anthropic-shaped stream carrying the marker, for the /v1/messages generator.
const ANTHROPIC_STREAM_EVENTS = [
  JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_reqid",
      role: "assistant",
      content: [],
      model: "claude-3-5-haiku-20241022",
      stop_reason: null,
      usage: { input_tokens: 5, output_tokens: 1 },
    },
  }),
  JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  }),
  JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: `here is ${RISKY_MARKER} in the stream` },
  }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({
    type: "message_delta",
    delta: { stop_reason: "end_turn" },
    usage: { output_tokens: 12 },
  }),
  JSON.stringify({ type: "message_stop" }),
];

// Fixed per service, so a log line proves WHICH upstream call it came from
// rather than just that some id was copied through.
const INPUT_REQUEST_ID = "ALIYUN-INPUT-REQ-0001";
const OUTPUT_REQUEST_ID = "ALIYUN-OUTPUT-REQ-0002";

// Matched content the real API echoes back in `RiskWords` / `RiskPositions`.
// The mock returns them exactly as green-cip does so the no-leak assertion
// has something real to catch (#153).
const RISK_WORDS = "riskwordleakcanary";

interface AliyunMock {
  baseUrl: string;
  close(): Promise<void>;
}

/**
 * Mock green-cip that mirrors the live endpoint's diagnostic surface: the
 * `x-acs-request-id` response header alongside the body's `RequestId`, a
 * multi-entry `Result` array, and the `RiskWords`/`RiskPositions` fields
 * that echo the offending text.
 */
async function startAliyunMock(): Promise<AliyunMock> {
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const params = new URLSearchParams(raw);
      const service = params.get("Service") ?? "";
      let content = "";
      try {
        const sp = JSON.parse(params.get("ServiceParameters") ?? "{}");
        content = typeof sp.content === "string" ? sp.content : "";
      } catch {
        // leave default
      }
      const isInput = service === "llm_query_moderation";
      const requestId = isInput ? INPUT_REQUEST_ID : OUTPUT_REQUEST_ID;
      const risky = content.includes(RISKY_MARKER);

      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.setHeader("x-acs-request-id", requestId);
      res.end(
        JSON.stringify({
          Code: 200,
          Message: "OK",
          RequestId: requestId,
          Data: {
            RiskLevel: risky ? "high" : "none",
            Result: risky
              ? [
                  {
                    Label: "inappropriate_oral",
                    Confidence: 100.0,
                    RiskWords: RISK_WORDS,
                    RiskPositions: [
                      { StartPos: 0, EndPos: 3, RiskWord: RISK_WORDS },
                    ],
                  },
                  { Label: "violent_incidents", Confidence: 100.0 },
