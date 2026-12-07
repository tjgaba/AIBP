import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { metricDelta, scrapeMetrics } from "../harness/metrics.js";

// AIBP-Cloud#1630: a customer relays DashScope's native services (rerank,
// multimodal embedding) and Cohere-style rerank APIs through passthrough
// routes, and every call was recorded with zero tokens and no model. None of
// those request bodies is an LLM envelope, so the route treated them as
// opaque and never read the response's usage.
//
// Each upstream below answers with the usage block the real provider
// returns for that API, and the recorded UsageEvent must carry the tokens
// the provider reported and the model the caller asked for:
//
//   - Jina rerank: `usage.total_tokens`
//   - Cohere rerank: `meta.billed_units.input_tokens`
//   - DashScope native text rerank: only `usage.total_tokens`
//   - DashScope native multimodal embedding: a flat `image_tokens` counted
//     beside `input_tokens` (44 + 64 = 108 = total_tokens)
//   - DashScope tongyi-embedding-vision: `input_tokens` already includes the
//     nested `input_tokens_details.image_tokens` breakdown (903, not 1799)
//   - DashScope native multimodal generation: the flat `image_tokens` is
//     already inside `input_tokens` (79, not 145), with its cache-hit and
//     reasoning counts carried through
//   - DashScope embedding with no `total_tokens`: images beside the text
//     (5 + 128 = 133)
//
// A streamed response to a newly recognised body is metered exactly as any
// opaque stream: DashScope native frames carry cumulative usage, and the
// total-less-completion prompt rule is a unary-response rule.

const CALLER_PLAINTEXT = "sk-ptr-rerank-ds-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "ptrrerankds";
const LOGSTORE = "ptr-rerank-ds";

interface Case {
  route: string;
  prefix: string;
  upstream: () => Promise<OpenAiUpstream>;
}

const CASES: Case[] = [
  {
    route: "ptr-jina-rerank",
    prefix: "/jina",
    upstream: () =>
      startOpenAiUpstream({
        nonStreamBody: {
          model: "jina-reranker-v2-base-multilingual",
          usage: { total_tokens: 37 },
          results: [{ index: 0, relevance_score: 0.9 }],
        },
      }),
  },
  {
    route: "ptr-cohere-rerank",
    prefix: "/cohere",
    upstream: () =>
      startOpenAiUpstream({
        nonStreamBody: {
          id: "cohere-rr-1",
          results: [{ index: 0, relevance_score: 0.8 }],
          meta: { api_version: { version: "2" }, billed_units: { search_units: 1, input_tokens: 51 } },
        },
      }),
  },
  {
    route: "ptr-ds-text-rerank",
    prefix: "/ds-rerank",
    upstream: () =>
      startOpenAiUpstream({
        nonStreamBody: {
          output: { results: [{ index: 0, relevance_score: 0.7 }] },
          usage: { total_tokens: 29 },
          request_id: "ds-rr-1",
        },
      }),
  },
  {
    route: "ptr-ds-mm-embed",
    prefix: "/ds-mm-embed",
    upstream: () =>
      startOpenAiUpstream({
        nonStreamBody: {
          output: { embeddings: [{ index: 0, embedding: [0.1, 0.2], type: "text" }] },
          usage: { input_tokens: 44, image_tokens: 64, total_tokens: 108 },
          request_id: "ds-emb-1",
        },
      }),
  },
  {
    route: "ptr-ds-vision-embed",
    prefix: "/ds-vision-embed",
    upstream: () =>
      startOpenAiUpstream({
        nonStreamBody: {
          output: { embeddings: [{ index: 0, embedding: [0.3], type: "image" }] },
          usage: {
            input_tokens: 903,
            input_tokens_details: { image_tokens: 896, text_tokens: 7 },
            output_tokens: 3,
            total_tokens: 906,
          },
          request_id: "ds-emb-2",
        },
      }),
  },
