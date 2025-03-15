import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import OpenAI, { toFile } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: first-class /v1/files + /v1/batches + /v1/fine_tuning/jobs (#720,
// AIBP-Cloud#873 §⑤). Pins the LiteLLM-baseline routing mechanism end to
// end against a real `aibp` binary:
//
//   1. A file uploaded with a routing hint (x-aibp-model header — the
//      OpenAI SDK path; multipart `model` field is the raw-HTTP path)
//      returns a GATEWAY id (`aibp-…`) embedding the Model.
//   2. Batch create referencing that id decodes it, lands on the right
//      provider with the RAW file id, and re-encodes every id in the
//      response.
//   3. Batch retrieve of a completed batch triggers the detached usage
//      attribution: the gateway itself downloads the output JSONL from
//      the provider (observable as a mock-side hit on
//      `/v1/files/<output>/content`).
//   4. Fine-tuning jobs route via the encoded `training_file` while the
//      body's `model` (the provider BASE model) forwards verbatim.
//
// All calls go through the official OpenAI Node SDK (files/batches/
// fineTuning namespaces) — the point of the surface is drop-in SDK
// compatibility.

const CALLER_PLAINTEXT = "sk-jobs-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

interface JobsUpstream {
  baseUrl: string;
  received: { method: string; path: string; body: string; headers: Record<string, string> }[];
  close(): Promise<void>;
}

/** Minimal OpenAI jobs-surface mock: files upload/retrieve/content,
 * batches create/retrieve/cancel, fine_tuning create/cancel. */
async function startJobsUpstream(): Promise<JobsUpstream> {
  const received: JobsUpstream["received"] = [];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const body = Buffer.concat(chunks).toString("utf8");
      const path = (req.url ?? "/").split("?")[0];
      received.push({
        method: req.method ?? "GET",
        path,
        body,
        headers: Object.fromEntries(
          Object.entries(req.headers).map(([k, v]) => [
            k,
            Array.isArray(v) ? v.join(",") : (v ?? ""),
          ]),
        ),
      });

      const json = (status: number, payload: unknown) => {
        res.statusCode = status;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify(payload));
      };

      if (req.method === "POST" && path === "/v1/files") {
        return json(200, {
          id: "file-e2e-in",
          object: "file",
          purpose: "batch",
          filename: "input.jsonl",
          bytes: body.length,
        });
      }
      if (req.method === "GET" && path === "/v1/files/file-e2e-out/content") {
        res.statusCode = 200;
        res.setHeader("content-type", "application/jsonl");
        return res.end(
          [
            JSON.stringify({
              id: "batch_req_1",
              custom_id: "r1",
              response: {
                status_code: 200,
                body: {
                  model: "gpt-4o-2024-08-06",
                  usage: { prompt_tokens: 11, completion_tokens: 4 },
                },
              },
            }),
            JSON.stringify({
              id: "batch_req_2",
              custom_id: "r2",
              response: {
                status_code: 200,
                body: {
                  model: "gpt-4o-2024-08-06",
                  usage: { prompt_tokens: 6, completion_tokens: 2 },
                },
              },
            }),
          ].join("\n") + "\n",
        );
      }
      if (req.method === "GET" && path.startsWith("/v1/files/")) {
        const id = path.split("/")[3];
        return json(200, { id, object: "file", purpose: "batch", filename: "input.jsonl" });
      }
      if (req.method === "POST" && path === "/v1/batches") {
        return json(200, {
          id: "batch_e2e_1",
          object: "batch",
          status: "validating",
          endpoint: "/v1/chat/completions",
          input_file_id: JSON.parse(body).input_file_id,
        });
      }
      if (req.method === "GET" && path === "/v1/batches/batch_e2e_1") {
        return json(200, {
          id: "batch_e2e_1",
          object: "batch",
          status: "completed",
          endpoint: "/v1/chat/completions",
          input_file_id: "file-e2e-in",
          output_file_id: "file-e2e-out",
        });
      }
      if (req.method === "POST" && path === "/v1/batches/batch_e2e_1/cancel") {
        return json(200, { id: "batch_e2e_1", object: "batch", status: "cancelling" });
      }
      if (req.method === "POST" && path === "/v1/fine_tuning/jobs") {
