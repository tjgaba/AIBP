import { createHash } from "node:crypto";
import { createServer, type IncomingHttpHeaders, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { pickFreePort } from "../harness/ports.js";

// E2E: a semantic router with a `classifier` block decides by one call to
// a hosted decision model (TypeSafe's jev) instead of by embeddings, and
// every semantic router — either backend — says on its access-log line how
// it decided (`semantic_route`, `semantic_score`, `semantic_fallback`).
//
// Real `aibp` binary + etcd + a mock TypeSafe endpoint + mock chat and
// embedding upstreams. The mock decision model answers by keyword in the
// prompt, so every decision is fixed:
//   "python"   -> code, confidence 0.93
//   "integral" -> math, confidence 0.9   (math's target excludes the caller)
//   "maybe"    -> code, confidence 0.3   (below min_confidence 0.5)
//   "boom"     -> HTTP 500
//   "slow"     -> answers after 2s        (timeout_ms is 500)
//   "garbage"  -> picks "poetry", which was never offered
//   "echoshape" -> 200 whose confidence is the prompt itself (wrong type)
//   "echopick"  -> picks the prompt itself, which was never offered

const CALLER_PLAINTEXT = "sk-semantic-classifier-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const TYPESAFE_SECRET = "ts-secret-e2e";

const INSTRUCTIONS =
  "Which route should handle this user request to an AI assistant?";

interface DecisionCall {
  path: string;
  headers: IncomingHttpHeaders;
  body: {
    state?: string;
    model?: string;
    questions?: Record<
      string,
      { type?: string; instructions?: string; criteria?: Record<string, string> }
    >;
  };
}

interface DecisionMock {
  baseUrl: string;
  calls: DecisionCall[];
  close(): Promise<void>;
}

async function startDecisionMock(): Promise<DecisionMock> {
  const calls: DecisionCall[] = [];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      const body = JSON.parse(raw || "{}") as DecisionCall["body"];
      calls.push({ path: req.url ?? "", headers: req.headers, body });
      const state = (body.state ?? "").toLowerCase();
      const answer = (choice: string, confidence: number) => {
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        res.end(
          JSON.stringify({
            model: "jev-1.13.0",
            answers: {
              route: {
                type: "choice",
                choice,
                probabilities: { [choice]: confidence },
                confidence,
              },
            },
            usage: { input_tokens: 300, output_tokens: 20 },
          }),
        );
      };
      if (state.includes("boom")) {
        res.statusCode = 500;
        res.end(JSON.stringify({ error: "internal" }));
      } else if (state.includes("slow")) {
        setTimeout(() => answer("code", 0.99), 2_000);
      } else if (state.includes("echoshape")) {
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        res.end(
          JSON.stringify({
            answers: { route: { type: "choice", choice: "code", confidence: body.state } },
          }),
        );
      } else if (state.includes("echopick")) {
        answer(body.state ?? "", 0.99);
      } else if (state.includes("garbage")) {
        answer("poetry", 0.99);
      } else if (state.includes("python")) {
        answer("code", 0.93);
      } else if (state.includes("integral")) {
        answer("math", 0.9);
      } else if (state.includes("maybe")) {
        answer("code", 0.3);
      } else {
        res.statusCode = 422;
        res.end(JSON.stringify({ error: "unexpected state in e2e" }));
      }
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    calls,
    async close() {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

/** Keyword `/v1/embeddings` mock; `fail` answers every call with 500. */
async function startEmbeddingMock(
  opts: { fail?: boolean } = {},
): Promise<{ baseUrl: string; close(): Promise<void> }> {
  const vector = (text: string): number[] => {
    const t = text.toLowerCase();
    if (t.includes("python")) return [1, 0, 0];
    if (t.includes("integral")) return [0, 1, 0];
    return [0, 0, 1];
  };
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      res.setHeader("content-type", "application/json");
      if (opts.fail) {
        res.statusCode = 500;
        res.end(JSON.stringify({ error: { message: "embedding upstream down" } }));
        return;
      }
      const body = JSON.parse(raw || "{}") as { input?: string | string[] };
      const inputs = Array.isArray(body.input) ? body.input : [body.input ?? ""];
      res.statusCode = 200;
      res.end(
        JSON.stringify({
          object: "list",
          model: "embed-mock",
          data: inputs.map((text, index) => ({
            object: "embedding",
            index,
            embedding: vector(text),
          })),
          usage: { prompt_tokens: 1, total_tokens: 1 },
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    async close() {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

function chatUpstreamReplying(content: string): Promise<OpenAiUpstream> {
  return startOpenAiUpstream({
    nonStreamBody: {
      id: `cmpl-${content}`,
      object: "chat.completion",
      created: 0,
      model: "gpt-4o-mini",
      choices: [
        { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
      ],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    },
  });
}

interface ChatResult {
  status: number;
  content: string | undefined;
  route: string | null;
  requestId: string;
  /** The error envelope of a non-200 answer. */
  error?: { message?: string; type?: string; code?: string };
}

/** The fields of one access-log line, as the text formatter writes them. */
function field(line: string, name: string): string | undefined {
  const m = new RegExp(`\\b${name}=("(?:[^"\\\\]|\\\\.)*"|\\S+)`).exec(line);
  if (!m) return undefined;
  return m[1].startsWith('"') ? (JSON.parse(m[1]) as string) : m[1];
}

describe("semantic classifier e2e", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let decisions: DecisionMock | undefined;
  const closers: Array<() => Promise<void>> = [];
  const rejectedIds: Record<string, string> = {};

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
