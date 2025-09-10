import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { EtcdClient, ProxyClient, SeedClient, spawnApp, waitConfigPropagation, type SpawnedApp } from "../harness/index.js";

// E2E: a streamed ensemble request carrying the OpenAI SDK's
// `stream_options: {include_usage: true}`. The panel members are called
// without streaming, and an OpenAI-protocol upstream refuses
// `stream_options` on such a call, so it must not reach them; the caller
// still gets its usage chunk.

const CALLER = "sk-ensemble-stream-options";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const ENSEMBLE = "ens-stream-options";

interface Received {
  model: string;
  body: Record<string, unknown>;
}

// Answers the way OpenAI does: `stream_options` without `stream` is a 400.
function startUpstream(received: Received[]): Server {
  return createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const body = JSON.parse(raw || "{}") as Record<string, unknown>;
      const model = String(body.model ?? "");
      received.push({ model, body });
      if (body.stream_options !== undefined && body.stream !== true) {
        res.writeHead(400, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            error: {
              message: "The 'stream_options' parameter is only allowed when 'stream' is enabled.",
              type: "invalid_request_error",
              param: "stream_options",
              code: null,
            },
          }),
        );
        return;
