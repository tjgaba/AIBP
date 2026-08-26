import { execFile } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { pickFreePort } from "../harness/ports.js";

const execFileP = promisify(execFile);

// E2E: every place a document points at a Model may name it by resource
// id (`<field>_id`) instead of by display name. The id decides when
// present, resolves against whatever name the model currently carries,
// and — when it names no model — degrades exactly the way a dangling
// name already does at that site.
//
// The five sites, and what each case observes:
//   routing target          `x-aibp-served-by`
//   ensemble panel + judge  the upstream model each sub-call asked for
//   semantic router         `x-aibp-served-by` / `x-aibp-route`
//   cache policy scope      `x-aibp-cache`
//   semantic guardrail      the 422 a fail-closed screen produces
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create).

const CALLER = "sk-model-ref-ids-e2e";
/**
 * A resource id no model carries. Used as BOTH an id and a name in the
 * paired "names no model" cases, so the two spellings produce the same
 * reference string and their errors are comparable byte for byte.
 */
const DANGLING = "11111111-2222-3333-4444-555555555555";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

/** Deterministic one-hot vectors, so every similarity is exactly 0 or 1. */
function keywordVector(text: string): number[] {
  const t = text.toLowerCase();
  if (t.includes("jailbreak")) return [1, 0, 0, 0];
  if (t.includes("contract")) return [0, 1, 0, 0];
  if (t.includes("weather")) return [0, 0, 1, 0];
  return [0, 0, 0, 1];
}

interface EmbeddingMock {
  baseUrl: string;
  close(): Promise<void>;
}

async function startEmbeddingMock(
  opts: { fail?: boolean } = {},
): Promise<EmbeddingMock> {
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      if (!req.url?.includes("/embeddings")) {
        res.statusCode = 404;
        res.end("{}");
        return;
      }
      if (opts.fail) {
        res.statusCode = 500;
        res.setHeader("content-type", "application/json");
        res.end(JSON.stringify({ error: { message: "embedding upstream down" } }));
        return;
      }
      let body: { input?: string | string[] };
      try {
        body = JSON.parse(raw || "{}") as { input?: string | string[] };
      } catch {
        res.statusCode = 400;
        res.end("{}");
        return;
      }
      const inputs = Array.isArray(body.input) ? body.input : [body.input ?? ""];
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          object: "list",
          model: "embed-mock",
          data: inputs.map((text, index) => ({
            object: "embedding",
            index,
            embedding: keywordVector(text),
          })),
          usage: { prompt_tokens: inputs.length, total_tokens: inputs.length },
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

describe("model references by resource id", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let chatUp: OpenAiUpstream | undefined;
  let embedMock: EmbeddingMock | undefined;
  let failingEmbedMock: EmbeddingMock | undefined;
  let etcdReachable = false;

  /** Model display name → resource id, for every model this suite seeds. */
  const ids: Record<string, string> = {};
  /** Model display name → the upstream model name its provider sees. */
  const upstreamNames: Record<string, string> = {};
  let chatPkId = "";
  let embedPkId = "";

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    chatUp = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-mr",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "answered" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });
    embedMock = await startEmbeddingMock();
    failingEmbedMock = await startEmbeddingMock({ fail: true });

    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(etcd, app.etcdPrefix);

    const chatPk = await seed.createProviderKey({
      display_name: "mr-chat-pk",
      secret: "sk-mock",
      api_base: `${chatUp.baseUrl}/v1`,
    });
    chatPkId = chatPk.id;
    const embedPk = await seed.createProviderKey({
      display_name: "mr-embed-pk",
      secret: "sk-mock",
      api_base: `${embedMock.baseUrl}/v1`,
    });
    const failPk = await seed.createProviderKey({
      display_name: "mr-embed-fail-pk",
      secret: "sk-mock",
      api_base: `${failingEmbedMock.baseUrl}/v1`,
    });

    // Each direct model asks its upstream for a DIFFERENT model name, so
    // the recorded request bodies say which target actually served —
    // the ensemble sub-calls carry no response header to read.
    const direct = async (name: string) => {
      const upstreamName = `up-${name}`;
      const created = await seed!.createModel({
        display_name: name,
        provider: "openai",
        model_name: upstreamName,
        provider_key_id: chatPkId,
      });
