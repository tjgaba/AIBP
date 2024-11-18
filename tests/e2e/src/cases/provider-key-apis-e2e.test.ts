import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  scrapeMetrics,
  spawnApp,
  sumMetric,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for `provider_keys[].apis` (AIBP-Cloud#1388 and the two-protocol
// upstream). One credential, one host, two protocol entry points — the
// shape DeepSeek/Zhipu/Kimi ship: an OpenAI-compatible path and an
// Anthropic-compatible one, plus no `/v1/responses` route at all.
//
// The mock below is deliberately path-strict, because that is the whole
// point of the field: a request that lands on the wrong path must fail
// visibly here rather than be absorbed by a mock that answers everything.

const CALLER_PLAINTEXT = "sk-pk-apis-e2e";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const CHAT_REPLY = {
  id: "chatcmpl-apis-1",
  object: "chat.completion",
  created: 1730000000,
  model: "upstream-model",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "from chat completions" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 11, completion_tokens: 5, total_tokens: 16 },
};

const MESSAGES_REPLY = {
  id: "msg_apis_1",
  type: "message",
  role: "assistant",
  model: "upstream-model",
  content: [{ type: "text", text: "from anthropic messages" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 12, output_tokens: 6 },
};

const COUNT_TOKENS_REPLY = { input_tokens: 42 };

// An OpenAI Responses-API reply, for the upstream that does implement
// the route — on a path of its own, so the test can tell the declared
// entry's base from `api_base`.
const RESPONSES_REPLY = {
  id: "resp_apis_1",
  object: "response",
  created_at: 1730000000,
  model: "upstream-model",
  status: "completed",
  output: [
    {
      type: "message",
      id: "msg_apis_1",
      role: "assistant",
      status: "completed",
      content: [{ type: "output_text", text: "from the responses route", annotations: [] }],
    },
  ],
  usage: { input_tokens: 9, output_tokens: 4, total_tokens: 13 },
};

interface DualProtocolUpstream {
  baseUrl: string;
  /** Every request the mock saw, in order. */
  seen: { method: string; path: string; body: string }[];
  close(): Promise<void>;
}

/**
 * An upstream that serves the OpenAI wire under `/v1` and the Anthropic
 * wire under `/anthropic/v1`, and has **no** `/v1/responses` route — the
 * exact combination `api_base` alone cannot describe.
 */
async function startDualProtocolUpstream(): Promise<DualProtocolUpstream> {
  const seen: DualProtocolUpstream["seen"] = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c as Buffer));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      const path = (req.url ?? "").split("?")[0].replace(/\/+$/, "");
      seen.push({ method: req.method ?? "", path, body });

      const json = (status: number, payload: unknown) => {
        const data = JSON.stringify(payload);
        res.writeHead(status, {
          "content-type": "application/json",
          "content-length": Buffer.byteLength(data),
        });
        res.end(data);
      };

      switch (path) {
        case "/v1/chat/completions":
          return json(200, CHAT_REPLY);
        case "/anthropic/v1/messages":
          return json(200, MESSAGES_REPLY);
        case "/anthropic/v1/messages/count_tokens":
          return json(200, COUNT_TOKENS_REPLY);
        case "/responses-host/v1/responses":
          return json(200, RESPONSES_REPLY);
        default:
          // Everything else — `/v1/responses` and `/v1/messages` included
          // — is absent, the way a chat-completions-only deployment and a
          // single-path vendor really behave.
          return json(404, { detail: "Not Found" });
      }
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    seen,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

function callGateway(
  app: SpawnedApp,
  path: string,
  body: unknown,
): Promise<Response> {
  return fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

describe("provider_keys[].apis — native surfaces and their entry points", () => {
  let app: SpawnedApp | undefined;
  let upstream: DualProtocolUpstream | undefined;
