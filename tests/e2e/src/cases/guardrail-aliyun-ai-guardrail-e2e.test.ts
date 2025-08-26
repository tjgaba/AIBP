import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: the `aliyun_ai_guardrail` guardrail (AIBP-Cloud#1070) moderates
// chat input and output against Aliyun's AI Guardrails product
// (`MultiModalGuard`) — a different product from TextModerationPlus,
// with a Suggestion-driven verdict computed by the Aliyun-side policy.
// We stand up a mock green-cip endpoint that answers Suggestion "block"
// for text containing RISKY_MARKER, "watch" for WATCH_MARKER, and
// "pass" otherwise, point the guardrail's `endpoint` override at it,
// and verify the full DP journey end-to-end with a real `aibp` binary
// + etcd + mock upstream. No control plane involved.
//
// References:
// - Aliyun MultiModalGuard <https://help.aliyun.com/zh/document_detail/2932956.html>
// - OpenAI / Azure `error.type: "content_filter"` envelope convention.

const CALLER_PLAINTEXT = "sk-aliyun-aig-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Letters survive percent-encoding inside the signed form body, so
// plain-letter markers are detectable in the raw request the mock receives.
const RISKY_MARKER = "aigblockmarker";
const WATCH_MARKER = "aigwatchmarker";
const MASK_MARKER = "aigmaskmarker";

interface AigMockRequest {
  action: string;
  service: string;
  sessionId?: string;
  chatId?: string;
  content: string;
  raw: string;
}

interface AigMock {
  baseUrl: string;
  requests: AigMockRequest[];
  close(): Promise<void>;
}

// Minimal mock of the green-cip MultiModalGuard RPC endpoint. Parses the
// form-urlencoded body, extracts Action + Service + the ServiceParameters
// JSON (content / sessionId / chatId), and answers the documented
// response shape with an overall Data.Suggestion. It does NOT verify the
// signature — signature correctness is pinned by a known-vector unit
// test in the dispatcher crate.
async function startAigMock(): Promise<AigMock> {
  const requests: AigMockRequest[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const params = new URLSearchParams(raw);
      const action = params.get("Action") ?? "";
      const service = params.get("Service") ?? "";
      let content = "";
      let sessionId: string | undefined;
      let chatId: string | undefined;
      try {
        const sp = JSON.parse(params.get("ServiceParameters") ?? "{}");
        content = typeof sp.content === "string" ? sp.content : "";
        sessionId = typeof sp.sessionId === "string" ? sp.sessionId : undefined;
        chatId = typeof sp.chatId === "string" ? sp.chatId : undefined;
      } catch {
        // leave defaults
      }
      requests.push({ action, service, sessionId, chatId, content, raw });

      const suggestion = content.includes(RISKY_MARKER)
        ? "block"
        : content.includes(MASK_MARKER)
          ? "mask"
          : content.includes(WATCH_MARKER)
            ? "watch"
            : "pass";
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      const detail =
        suggestion === "mask"
          ? {
              Type: "sensitiveData",
              Level: "S2",
              Suggestion: "mask",
              Result: [
                {
                  Label: "1814",
                  Level: "S2",
                  // The doc-shaped desensitized rewrite of the submitted
                  // content — what the DP must write back into the body.
                  Ext: {
                    Desensitization: content.replaceAll(MASK_MARKER, "[MASKED]"),
                    SensitiveData: [MASK_MARKER],
                  },
                },
              ],
            }
          : {
              Type: "contentModeration",
              Level: suggestion === "block" ? "high" : "none",
              Suggestion: suggestion,
              Result: [
                {
                  Label:
                    suggestion === "block" ? "violent_incidents" : "nonLabel",
                  Level: suggestion === "block" ? "high" : "none",
                },
              ],
            };
      res.end(
        JSON.stringify({
          Code: 200,
          Message: "OK",
          RequestId: "mock-aig-req-1",
          Data: {
            Detail: [detail],
            Suggestion: suggestion,
          },
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    requests,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

describe("aliyun AI guardrail e2e: MultiModalGuard suggestion drives the verdict", () => {
  let app: SpawnedApp | undefined;
  let benignUpstream: OpenAiUpstream | undefined;
  let riskyOutputUpstream: OpenAiUpstream | undefined;
  let maskOutputUpstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let aig: AigMock | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
