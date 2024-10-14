import { createHash } from "node:crypto";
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

// E2E: a Cohere Provider Key serves chat, embeddings and rerank whichever
// of its two documented base URLs it was configured with — the bare host
// (`https://api.cohere.com`) or Cohere's OpenAI-compatibility base
// (`https://api.cohere.ai/compatibility/v1`). Chat and embeddings belong on
// Cohere's OpenAI-compatible surface under `/compatibility/v1`; rerank has
// no counterpart there and belongs on the native `/v2/rerank`.
//
// References: <https://docs.cohere.com/docs/compatibility-api>,
// <https://docs.cohere.com/reference/rerank>.

const CALLER_PLAINTEXT = "sk-cohere-upstream-urls";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const auth = { authorization: `Bearer ${CALLER_PLAINTEXT}`, "content-type": "application/json" };

// One body each route's response handling accepts.
const BODY = {
  id: "cohere-mock",
  object: "chat.completion",
  created: 1,
  model: "cohere-mock",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
  results: [{ index: 0, relevance_score: 0.9 }],
  meta: { billed_units: { search_units: 1 } },
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};

// The third form is the native versioned base an operator may have set by
// hand (`https://api.cohere.com/v2`), which rerank used to append to.
type BaseForm = "bare host" | "compatibility base" | "versioned base";
const forms: BaseForm[] = ["bare host", "compatibility base", "versioned base"];
const apiBase = (form: BaseForm, base: string) =>
  form === "bare host" ? base : form === "compatibility base" ? `${base}/compatibility/v1` : `${base}/v2`;

const routes = [
  {
    route: "chat",
    path: "/v1/chat/completions",
    upstreamPath: "/compatibility/v1/chat/completions",
    model: "command-a-03-2025",
    body: (model: string) => ({ model, messages: [{ role: "user", content: "hi" }] }),
  },
  {
    route: "embeddings",
    path: "/v1/embeddings",
    upstreamPath: "/compatibility/v1/embeddings",
    model: "embed-v4.0",
    body: (model: string) => ({ model, input: "hi" }),
  },
  {
