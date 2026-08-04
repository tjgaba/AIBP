import { createHash } from "node:crypto";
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

// E2E: /v1/embeddings against a Google AI Studio (`provider: "google"`)
// Model, which the gateway reaches through Gemini's OpenAI-compatible
// `/v1beta/openai/embeddings` endpoint.
//
// That endpoint serialises from proto3, so it omits every zero-valued
// field: `data[].index` is absent on the first (or only) vector, and the
// response carries no `usage` block. The bodies below are the shapes
// Gemini returned for `gemini-embedding-001` (captured from live calls),
// shortened to two floats.

const CALLER_PLAINTEXT = "sk-gemini-compat-embed-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const MODEL = "gemini-compat-embed";

const SINGLE_RESPONSE = {
  object: "list",
  model: "gemini-embedding-001",
  data: [{ object: "embedding", embedding: [0.11, -0.22] }],
};

const BATCH_RESPONSE = {
  object: "list",
  model: "gemini-embedding-001",
  data: [
    { object: "embedding", embedding: [0.11, -0.22] },
    { object: "embedding", index: 1, embedding: [0.33, -0.44] },
  ],
};

describe("Gemini OpenAI-compatible /v1/embeddings", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let proxy: ProxyClient;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Consumed in test order: single input first, then batch.
    upstream = await startOpenAiUpstream({
      scriptedResponses: [{ nonStreamBody: SINGLE_RESPONSE }, { nonStreamBody: BATCH_RESPONSE }],
    });
