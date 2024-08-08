import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { pickFreePort } from "../harness/ports.js";

// E2E: the semantic router honors its MEMBERS' own gates (model-kind
// audit — the semantic selection path used to bypass every one of
// them, while routing groups enforce all of them per target):
//
//   1. A route target excluded by its `allowed_cidrs` is a hard miss:
//      the request falls through to `default` and the served-route
//      header is cleared.
//   2. Route target AND default both excluded → the same 403 the entry
//      gate produces, leaking no member names.
//   3. A route target in request-path cooldown (tripped by a 500) is
//      skipped on the NEXT request — health is consumed at selection,
//      not just recorded.
//   4. The embed sub-call inherits the embedding model's own `timeout`
//      when the router sets no `embedding_timeout_ms` — a hung
//      embedding upstream degrades via `on_embedding_failure` instead
//      of stalling the request unbounded.
//   5. The router's own top-level `retries` is the group slot of the
//      member → group → deployment-default retry chain (a semantic
//      parent has no `routing` block to carry it).

const CALLER_PLAINTEXT = "sk-semantic-gates-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

function keywordVector(text: string): number[] {
  const t = text.toLowerCase();
  if (t.includes("code") || t.includes("python")) return [0, 1, 0, 0];
  return [0, 0, 0, 1];
}

interface EmbeddingMock {
  baseUrl: string;
  close(): Promise<void>;
}

/** Deterministic keyword-vector `/v1/embeddings` mock; `delayMs` holds
 * every response open to model a hung embedding upstream. */
async function startEmbeddingMock(opts: { delayMs?: number } = {}): Promise<EmbeddingMock> {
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
      const respond = () => {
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
      };
      if (opts.delayMs) setTimeout(respond, opts.delayMs);
      else respond();
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    async close() {
      server.closeAllConnections?.();
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
      });
    },
  };
}

function chatBody(content: string) {
  return {
    id: `cmpl-${content}`,
    object: "chat.completion",
    created: 0,
    model: "gpt-4o-mini",
    choices: [
      { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
}

describe("semantic router member gates e2e", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];
  const embedMocks: EmbeddingMock[] = [];

  async function chatUpstream(
    content: string,
    extra: Parameters<typeof startOpenAiUpstream>[0] = {},
  ): Promise<OpenAiUpstream> {
    const u = await startOpenAiUpstream({ nonStreamBody: chatBody(content), ...extra });
    upstreams.push(u);
    return u;
  }

  async function directModel(
    displayName: string,
    upstream: OpenAiUpstream,
    extra: Record<string, unknown> = {},
  ): Promise<void> {
    if (!seed) throw new Error("seed not ready");
    const pk = await seed.createProviderKey({
      display_name: `${displayName}-pk`,
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: displayName,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
      ...extra,
