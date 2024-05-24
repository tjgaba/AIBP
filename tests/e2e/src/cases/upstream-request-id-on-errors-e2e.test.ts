import { createHash } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  eventStreamException,
  slsLogsFor,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a provider names each call it answers with a request id of its own,
// in a response header — and that id is what its support asks for about a
// call that failed. A failed attempt has no response object to read an id
// from, and a token count's answer carries none, so the header is the only
// place it exists.
//
// The contract read back here, for every provider family the gateway
// dispatches to:
//   - each failed attempt's usage event carries the id of the response that
//     failed it (`provider_request_id`);
//   - a `/v1/messages/count_tokens` event carries the id of the count, and
//     so does a success whose response has no id of its own (an embedding,
//     a Bedrock answer), while one that has an id keeps it;
//   - the failed request's access-log line carries the id, and names the
//     provider the request was sent to rather than `unknown`, on every
//     route.

const CALLER = "sk-upstream-request-id-errors";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const CREDENTIAL_REF = "e2e";
const LOGSTORE = "upstream-request-id-store";

const OPENAI = "urid-openai";
const OPENAI_RETRIED = "urid-openai-retried";
const OPENAI_OK = "urid-openai-ok";
const BEDROCK_OK = "urid-bedrock-nova-ok";
const ANTHROPIC = "urid-anthropic";
const AZURE = "urid-azure";
const BEDROCK = "urid-bedrock-nova";
const BEDROCK_CLAUDE = "urid-bedrock-claude";
const VERTEX = "urid-vertex-gemini";
const DECISIONS = "urid-decisions";

// The id each upstream answers with, keyed off what it was asked, so a
// matching row proves WHICH response the id was read from.
let retriedCalls = 0;

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
  });
}

async function startUpstream(): Promise<{ server: Server; baseUrl: string }> {
  const server = createServer(async (req, res) => {
    await readBody(req);
    const path = decodeURIComponent((req.url ?? "/").split("?")[0]);
    const fail = (status: number, headers: Record<string, string>, body: unknown) => {
      res.writeHead(status, { "content-type": "application/json", ...headers });
      res.end(JSON.stringify(body));
    };
    const openAiError = { error: { message: "rejected by the mock", type: "invalid_request_error" } };

    // Bedrock runtime: the AWS SDK's own operations.
    if (path.startsWith("/model/")) {
      const awsId = (tag: string) => ({ "x-amzn-requestid": `amzn-${tag}` });
      if (path.endsWith("/count-tokens")) {
        res.writeHead(200, { "content-type": "application/json", ...awsId("count") });
        res.end(JSON.stringify({ inputTokens: 21 }));
        return;
      }
      if (path.includes("nova-ok") && path.endsWith("/converse")) {
        res.writeHead(200, { "content-type": "application/json", ...awsId("converse-ok") });
        res.end(
          JSON.stringify({
            output: { message: { role: "assistant", content: [{ text: "ok" }] } },
            stopReason: "end_turn",
            usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
            metrics: { latencyMs: 1 },
          }),
        );
        return;
      }
      if (path.endsWith("/converse-stream")) {
        // Committed 200, then a modeled exception before any content.
        res.writeHead(200, { "content-type": "application/vnd.amazon.eventstream", ...awsId("stream") });
        res.end(eventStreamException("throttlingException", { message: "slow down" }));
        return;
      }
      const tag = path.endsWith("/converse") ? "converse" : "invoke";
      return fail(
        400,
        { ...awsId(tag), "x-amzn-errortype": "ValidationException:http://internal.amazon.com/coral/com.amazon.bedrock/" },
        { message: "The provided model identifier is invalid." },
      );
    }
    // Vertex AI.
    if (path.includes("/projects/")) {
      return fail(
        400,
        { "x-goog-request-id": "goog-generate" },
        { error: { code: 400, message: "Invalid argument.", status: "INVALID_ARGUMENT" } },
      );
    }
    // Azure OpenAI sends two ids; `x-request-id` is the one asked for first.
    if (path.includes("/openai/deployments/")) {
      return fail(429, { "x-request-id": "azure-chat", "apim-request-id": "azure-apim" }, {
        error: { code: "429", message: "Rate limit is exceeded." },
      });
    }
    // Anthropic.
    if (path.startsWith("/ant/")) {
      if (path.endsWith("/count_tokens")) {
        res.writeHead(200, { "content-type": "application/json", "request-id": "req_ant_count" });
        res.end(JSON.stringify({ input_tokens: 13 }));
        return;
      }
      return fail(400, { "request-id": "req_ant_messages" }, {
        type: "error",
        error: { type: "invalid_request_error", message: "rejected by the mock" },
      });
    }
    // Decisions, on its own provider.
    if (path.startsWith("/dec/")) {
      return fail(400, { "x-request-id": "dec-systemone" }, { detail: "rejected by the mock" });
    }
