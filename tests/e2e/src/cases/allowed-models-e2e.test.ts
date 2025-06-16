import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: ApiKey.allowed_models enforcement. The caller's key permits
// only `am-allowed`; calling `am-forbidden` (a model that exists in
// the snapshot but is NOT in the key's allowed list) must return 403
// without ever touching the upstream. The OpenAI SDK surfaces the
// 403 as APIError.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) and
// OpenAI error-envelope spec
// (https://platform.openai.com/docs/guides/error-codes/api-errors).

const CALLER_PLAINTEXT = "sk-am-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("allowed_models e2e: 403 on disallowed model, upstream untouched", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Single ProviderKey + two Models. They share the upstream so
    // upstream.receivedRequests is a single source of truth — if the
    // forbidden call leaks through, it will register here.
    const pk = await seed.createProviderKey({
      display_name: "am-e2e-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "am-allowed",
      provider: "openai",
      model_name: "gpt-4o-mini",
