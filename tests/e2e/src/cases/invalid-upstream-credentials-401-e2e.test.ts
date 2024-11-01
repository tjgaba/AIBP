import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a customer-fixable upstream *credential* error must surface to
// the client as a 401 authentication_error, not a 400 or 500
// (#367 follow-up). This is the credential sibling of
// invalid-upstream-config-400-e2e: there the misconfig is request/
// routing shape (no api_base) → 400; here the ProviderKey has a valid
// api_base but a secret that can't be a valid Authorization header
// value (a newline-injected key), so the bridge can't build the auth
// header and errors before dispatch. Auth-material problems map to 401
// (auth-material, not a request-shape 400), so SDKs that branch
// on 401 to refresh credentials classify it right. (An empty secret is
// the same error class but is rejected earlier by the admin schema's
// min-length check, so this drives the post-admit header-bytes guard.)

const CALLER_PLAINTEXT = "sk-invalid-cred-401";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("invalid upstream credentials maps to 401 e2e", () => {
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

    // Valid api_base (routing shape is fine) but a secret that can't be
    // an Authorization header value (embedded newline) — the openai
    // bridge's api_key() guard rejects this before dispatch as a
    // credential problem.
    const pk = await seed.createProviderKey({
      display_name: "invalid-cred-pk",
      secret: "sk-live\n-injected",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
