import { createHash } from "node:crypto";
import OpenAI from "openai";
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

// E2E: OpenAI client → OpenAI-compatible upstream — `/v1/embeddings`
// tolerates a usage block that omits `prompt_tokens`.
//
// Pins issue #474: Jina's OpenAI-compatible `/v1/embeddings` returns
// `usage.total_tokens` only, omitting `prompt_tokens`. The gateway's
// `OpenAiEmbedUsage` declared `prompt_tokens` as a required field, so
// serde rejected the body and the gateway surfaced
// `502 upstream_decode_error` even though the upstream returned 200.
//
// What this spec proves: an embeddings response whose `usage` has only
// `total_tokens` returns 200 to the SDK with the vectors intact.

const CALLER_PLAINTEXT = "sk-openai-embed-missing-pt-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FLOAT_VECTOR = [0.1, -0.2, 0.3];

// Jina-shape response: `usage` carries `total_tokens` only.
const JINA_SHAPE_RESPONSE = {
  object: "list",
  model: "jina-embeddings-v5-text-small",
  data: [{ index: 0, object: "embedding", embedding: FLOAT_VECTOR }],
  usage: { total_tokens: 6 },
};

describe("OpenAI /v1/embeddings tolerates missing usage.prompt_tokens (#474)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
