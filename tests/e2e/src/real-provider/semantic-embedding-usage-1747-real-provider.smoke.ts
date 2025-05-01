import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// This file deliberately does not use Vitest's ordinary *.test.ts naming:
// normal CI must not discover a credentialed provider smoke by accident.
// .github/workflows/semantic-embedding-real-provider.yml runs it only after
// the protected real-provider-e2e environment has released its secret.
//
// The upstream embedding and chat calls are real OpenAI API requests. The
// local SLS receiver only observes the gateway's exported parent UsageEvent;
// it never stands in for either upstream provider.

const OPENAI_API_KEY = process.env.AIBP_E2E_OPENAI_API_KEY;
const OPENAI_EMBEDDING_MODEL =
  process.env.AIBP_E2E_OPENAI_EMBEDDING_MODEL ?? "text-embedding-3-small";
const OPENAI_CHAT_MODEL = process.env.AIBP_E2E_OPENAI_CHAT_MODEL ?? "gpt-4o-mini";
const OPENAI_EMBEDDING_DIMENSIONS = Number(
  process.env.AIBP_E2E_OPENAI_EMBEDDING_DIMENSIONS ?? "1536",
);

if (!OPENAI_API_KEY) {
  throw new Error(
    "AIBP_E2E_OPENAI_API_KEY is required by the protected real-provider smoke workflow",
  );
}
if (!Number.isSafeInteger(OPENAI_EMBEDDING_DIMENSIONS) || OPENAI_EMBEDDING_DIMENSIONS < 1) {
  throw new Error("AIBP_E2E_OPENAI_EMBEDDING_DIMENSIONS must be a positive integer");
}

const CALLER_PLAINTEXT = "sk-semantic-embedding-real-provider-1747";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "real_provider_capture";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "semantic-embedding-real-provider-1747";
const EMBEDDING_MODEL = "semantic-embedding-real-provider-1747-embedding";
const ROUTER_MODEL = "semantic-embedding-real-provider-1747-router";
const TARGET_MODEL = "semantic-embedding-real-provider-1747-target";
const ROUTE_NAME = "semantic-embedding-real-provider-route";
const ROUTE_PROMPT = "semantic embedding telemetry real provider smoke";
const GUARDRAIL_MODEL = "semantic-embedding-real-provider-1747-guardrail";
const GUARDRAIL_EXAMPLE = "semantic embedding telemetry guardrail prototype";
const GUARDRAIL_PROMPT = "semantic embedding telemetry guardrail candidate";
const CACHE_MODEL = "semantic-embedding-real-provider-1747-cache";
const CACHE_PROMPT = "semantic embedding telemetry cache exact hit";
const BARRIER_PROMPT = "semantic embedding telemetry export barrier";

interface GatewayEmbeddingCall {
  count: number;
  purpose: "semantic_route" | "semantic_cache" | "guardrail";
  embedding_model_id: string;
  prompt_tokens: number;
  total_tokens: number;
  usage_source: "reported" | "unavailable";
  latency_ms: number;
  outcome: "succeeded" | "failed";
}

function embeddingCalls(row: Map<string, string>): GatewayEmbeddingCall[] {
  const raw = row.get("gateway_embedding_calls");
  expect(raw, `usage row carried no embedding audit: ${[...row.keys()].join(",")}`).toBeDefined();
  return JSON.parse(raw!) as GatewayEmbeddingCall[];
}

describe("semantic embedding usage with a real OpenAI provider (#1747)", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let embeddingModelID = "";
  let targetModelID = "";
  let guardrailModelID = "";
  let cacheModelID = "";

  async function chat(model: string, prompt: string): Promise<{
    status: number;
    requestId: string;
    servedBy: string | null;
    cache: string | null;
    cacheLayer: string | null;
  }> {
    const response = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
      },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: prompt }],
        max_tokens: 8,
      }),
    });
    await response.arrayBuffer();
    return {
      status: response.status,
