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

// E2E: caller-authentication baseline. The four user journeys
// pinned here are the gateway's entry contract — every other
// e2e test assumes the caller is authenticated, but nothing
// previously verified what happens when the auth handshake fails.
//
// Pinned scenarios (all caller-side, all expecting an OpenAI-shape
// error envelope without the upstream ever being touched):
//
//   1. No `Authorization` header at all
//   2. `Authorization` header present but malformed (not `Bearer …`)
//   3. `Bearer <plaintext>` where the plaintext is not a registered
//      ApiKey hash
//   4. The admin API rejects a wrong admin bearer
//
// Reference:
// - OpenAI Chat Completions API spec
//   <https://platform.openai.com/docs/api-reference/chat/create>
// - OpenAI authentication doc
//   <https://platform.openai.com/docs/api-reference/authentication>
// - RFC 6750 §3 Bearer token error format
//   <https://datatracker.ietf.org/doc/html/rfc6750#section-3>

const VALID_PLAINTEXT = "sk-auth-baseline-valid";
const VALID_KEY_HASH = createHash("sha256")
  .update(VALID_PLAINTEXT)
  .digest("hex");
const UNKNOWN_PLAINTEXT = "sk-auth-baseline-unregistered";

describe("auth baseline e2e: missing/malformed/unknown bearer all fail closed", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    // Held-back: this test drives the Admin API surface itself, so it
    // keeps the admin listener bound (the suite default is now admin-off).
    app = await spawnApp({ admin: true });
    seed = new SeedClient(etcd, app.etcdPrefix);

    // A single Model + ProviderKey + ApiKey configured. The valid
    // ApiKey is what makes the negative cases meaningful: failing
    // auth must happen even though a valid key exists; failing auth
    // must NOT degrade to "any-key-works".
    const pk = await seed.createProviderKey({
      display_name: "auth-baseline-pk",
      // Canonical credential spelling; most other cases still seed the
