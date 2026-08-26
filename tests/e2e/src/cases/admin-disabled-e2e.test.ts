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

// E2E: the gateway runs with the admin listener switched off
// (`admin.enabled = false`), the shape it takes once the Admin API is
// removed. Resources reach the gateway declaratively — never the Admin
// API — and the full request path must still work, with the
// metrics/status listener as the only feedback surface. Both resource
// sources are covered, because they bind the admin surface through
// distinct store variants (etcd vs the file-managed snapshot):
//   - etcd source, seeded straight to etcd via SeedClient;
//   - standalone `resources_file`, loaded from a declarative file.

const ETCD_CALLER_PLAINTEXT = "sk-admin-off-etcd-caller";
const ETCD_CALLER_KEY_HASH = createHash("sha256")
  .update(ETCD_CALLER_PLAINTEXT)
  .digest("hex");

const FILE_CALLER_PLAINTEXT = "sk-admin-off-file-caller";
// `key_env` sugar: the plaintext travels to the gateway via this env var
// (never `AIBP_`-prefixed — the config loader claims that namespace).
const FILE_CALLER_KEY_ENV = "ADMIN_OFF_FILE_CALLER_KEY";

/**
 * With `admin.enabled = false` the admin port is never bound, so a
 * connection to it is refused (the port was reserved by the harness, but
 * nothing listens). Assert the specific connection-refused cause rather
 * than any throw, so a wrongly-bound listener — or a DNS/abort error —
 * can't satisfy the check.
 */
async function expectAdminPortRefused(adminUrl: string): Promise<void> {
  let caught: unknown;
  try {
    await fetch(`${adminUrl}/admin/v1/health`);
  } catch (e) {
    caught = e;
  }
  expect(caught).toBeDefined();
  const code = (caught as { cause?: { code?: string } } | undefined)?.cause
    ?.code;
  expect(code).toBe("ECONNREFUSED");
}

describe("admin disabled, etcd source: gateway serves seeded-via-etcd config with no admin listener", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    // No admin listener is bound — spawnApp gates readiness on the proxy
    // and the metrics listener instead of the admin health endpoint.
    app = await spawnApp({ admin: false });
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "admin-off-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "admin-off-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: ETCD_CALLER_KEY_HASH,
      allowed_models: ["admin-off-model"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("a request seeded only through etcd succeeds with the admin listener off", async (ctx) => {
    if (!etcdReachable || !app) {
      ctx.skip();
      return;
    }

    const client = new OpenAI({
      apiKey: ETCD_CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
