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

// E2E: provider_key.api_base tolerates an operator pasting the full
// upstream URL (endpoint suffix included). The bridge strips the known
// suffix before appending its own path, so the request still lands at
// the canonical endpoint instead of `…/chat/completions/chat/completions`.
//
// Two scenarios per provider category:
//   - OpenAI-compat bridge: api_base ending in `/chat/completions` is
//     stripped; final upstream request path is `/chat/completions`.
//   - Anthropic bridge: api_base ending in `/v1/messages` is stripped;
//     final upstream request path is `/v1/messages`.
//
// The unit suites in `crates/aibp-provider-openai` and
// `crates/aibp-provider-anthropic` cover the canonical-host /v1
// normalization (e.g. pasting `https://api.openai.com` without `/v1`).
// That path can only be exercised against the real OpenAI host, so the
// e2e here narrows to the host-agnostic suffix-stripping contract.
//
// References:
//   - OpenAI Chat Completions API spec
//     <https://platform.openai.com/docs/api-reference/chat/create>
//   - Anthropic Messages API spec
//     <https://docs.anthropic.com/en/api/messages>

const OPENAI_CALLER_PLAINTEXT = "sk-api-base-openai-e2e";
const OPENAI_CALLER_KEY_HASH = createHash("sha256")
  .update(OPENAI_CALLER_PLAINTEXT)
  .digest("hex");
const ANTHROPIC_CALLER_PLAINTEXT = "sk-api-base-anthropic-e2e";
const ANTHROPIC_CALLER_KEY_HASH = createHash("sha256")
  .update(ANTHROPIC_CALLER_PLAINTEXT)
  .digest("hex");

describe("api_base tolerance e2e: endpoint suffix is stripped before dispatch", () => {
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
