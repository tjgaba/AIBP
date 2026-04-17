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

// E2E: /v1/embeddings end-to-end. Embeddings is one of the two
// most-used LLM API surfaces (alongside chat completions) — every
// RAG / semantic-search application in production hits this
// endpoint thousands of times per request batch. Prior to this
// file, the gateway had **zero** e2e coverage on /v1/embeddings.
//
// Two user journeys pinned:
//
//   1. Array input — `client.embeddings.create({input: [s1, s2, s3]})`
//      returns N embeddings in the SAME order as the input array.
//      A regression that re-ordered, deduplicated, or truncated the
//      array would break every batched embedding caller.
//
//   2. Single-string input — `client.embeddings.create({input: "hi"})`
//      reaches the upstream as `input: "hi"` (string) per docs §4.4
//      "both pass through" — NOT silently coerced to `["hi"]`. The
//      pre-#162-fix gateway always normalised to an array on the
//      upstream wire, contradicting the published contract. The
//      caller-side response shape is identical for both forms; the
//      contract violation is operator-visible via packet captures
//      / billing reconciliation.
//
// The case pins the upstream-side wire shape: the gateway hits
// `/v1/embeddings` (not `/v1/chat/completions`), the body is
// OpenAI-shape with the configured upstream model id (display name
// → upstream model_name translation), and the caller's input
// reaches the upstream verbatim.
//
// References:
// - OpenAI Embeddings API spec
//   <https://platform.openai.com/docs/api-reference/embeddings/create>
// - Gateway's own /v1/embeddings contract: `docs/api-proxy.md` §4.4
// - OpenAI Node SDK embeddings client
//   <https://github.com/openai/openai-node/blob/master/src/resources/embeddings.ts>

const CALLER_PLAINTEXT = "sk-emb-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Pinning the upstream's exact embedding values (not the harness
// default) so a regression that synthesized different vectors or
// re-normalized them would surface here.
const VEC_HELLO = [0.11, 0.22, 0.33, 0.44, 0.55];
const VEC_WORLD = [-0.5, -0.4, -0.3, -0.2, -0.1];
const VEC_FOO = [0.01, 0.02, 0.03, 0.04, 0.05];

describe("embeddings e2e: /v1/embeddings dispatch + response passthrough", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
    });
