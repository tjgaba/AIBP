import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { gunzipSync } from "node:zlib";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient, ProxyClient, SeedClient, pickFreePort, spawnApp,
  waitConfigPropagation, type SpawnedApp,
} from "../harness/index.js";

const KEY = "sk-cache-write-usage-test";
const surfaces = ["chat/completions", "messages", "responses", "completions", "responses-bridge"];
const cases = surfaces.flatMap((surface) => (surface === "completions" ? [false] : [false, true]).flatMap((stream) =>
  [37, 0, undefined].map((write) => ({
    surface, stream, write,
    model: `write-${surface.replaceAll("/", "-")}-${stream}-${write ?? "absent"}`,
  })),
));

describe("OpenAI cache-write usage survives every supported entry point", () => {
  let app: SpawnedApp | undefined;
  let server: Server | undefined;
  let reachable = false;
  const logs: Record<string, unknown>[] = [];
  let intakeError: unknown;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    reachable = await etcd.ping();
    if (!reachable) return;
    server = createServer(async (req, res) => {
      const parts: Buffer[] = [];
      for await (const part of req) parts.push(Buffer.from(part));
      const bytes = Buffer.concat(parts);
      if (req.url === "/api/v2/logs") {
        try { logs.push(...JSON.parse(gunzipSync(bytes).toString())); }
        catch (error) { intakeError = error; }
        res.writeHead(202).end();
        return;
      }
      const request = JSON.parse(bytes.toString());
      const write = request.model.endsWith("absent") ? undefined
        : request.model.endsWith("-37") ? 37 : 0;
      const details = { cached_tokens: 19, ...(write === undefined ? {} : { cache_write_tokens: write }) };
      const responses = req.url === "/v1/responses";
      const usage = responses
        ? { input_tokens: 101, output_tokens: 11, total_tokens: 112, input_tokens_details: details }
        : { prompt_tokens: 101, completion_tokens: 11, total_tokens: 112, prompt_tokens_details: details };
      const response = responses ? {
        id: "resp-write", object: "response", model: request.model, status: "completed",
        output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "ok" }] }], usage,
      } : {
        id: "chatcmpl-write", object: "chat.completion", created: 1, model: request.model,
        choices: [{ index: 0, text: "ok", message: { role: "assistant", content: "ok" }, finish_reason: "stop" }], usage,
      };
      if (!request.stream) {
        res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(response));
