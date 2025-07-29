import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: the `aliyun_text_moderation` guardrail (#603) moderates chat
// input and output against Aliyun's content-safety guardrail
// (`TextModerationPlus`). We stand up a mock green-cip endpoint that
// grades any text containing RISKY_MARKER as RiskLevel "high" and
// everything else "none", point the guardrail's `endpoint` override at
// it, and verify the full DP journey end-to-end with a real `aibp`
// binary + etcd + mock upstream. No control plane involved.
//
// References:
// - Aliyun TextModerationPlus (llm_query_moderation / llm_response_moderation)
//   <https://help.aliyun.com/zh/document_detail/2671445.html>
// - OpenAI / Azure `error.type: "content_filter"` envelope convention.

const CALLER_PLAINTEXT = "sk-aliyun-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Letters survive percent-encoding inside the signed form body, so a
// plain-letter marker is detectable in the raw request the mock receives.
const RISKY_MARKER = "aliyunriskymarker";

interface AliyunMockRequest {
  service: string;
  sessionId?: string;
  content: string;
  raw: string;
}

interface AliyunMock {
  baseUrl: string;
  requests: AliyunMockRequest[];
  close(): Promise<void>;
}

// Minimal mock of the green-cip TextModerationPlus RPC endpoint. Parses
// the form-urlencoded body, extracts Service + the ServiceParameters JSON
// (content + sessionId), and returns "high" when the content carries the
// marker. It does NOT verify the signature — signature correctness is
// pinned by a known-vector unit test in the dispatcher crate.
async function startAliyunMock(): Promise<AliyunMock> {
  const requests: AliyunMockRequest[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const params = new URLSearchParams(raw);
      const service = params.get("Service") ?? "";
      let content = "";
      let sessionId: string | undefined;
      try {
        const sp = JSON.parse(params.get("ServiceParameters") ?? "{}");
        content = typeof sp.content === "string" ? sp.content : "";
        sessionId = typeof sp.sessionId === "string" ? sp.sessionId : undefined;
      } catch {
        // leave defaults
      }
      requests.push({ service, sessionId, content, raw });

      const risky = content.includes(RISKY_MARKER);
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          Code: 200,
          Data: {
            RiskLevel: risky ? "high" : "none",
            Result: [{ Label: risky ? "violent_content" : "nonLabel" }],
          },
          RequestId: "mock-req-1",
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
