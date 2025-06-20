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

// E2E: an upstream event stream is read by the event-stream rules, whatever
// line ending it uses.
//
// The spec lets a line end in `\r\n`, `\n` or a bare `\r`, and lets the stream
// open with a UTF-8 BOM. An upstream that frames with bare `\r` is a valid
// SSE server, so the gateway has to read it the way a browser `EventSource`
// would: every frame on the typed chat path, and on the native passthrough
// relays every frame restamped with the caller's alias while its bytes keep
// the upstream's own framing.

const CALLER_PLAINTEXT = "sk-sse-line-terminators-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

/** What the provider answers with — never what the caller should see. */
const UPSTREAM_REPORTED_MODEL = "provider-model-v1-20260101";

describe("sse line terminators e2e: a CR-framed upstream is read like any other", () => {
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
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
  });

  /** Seed a provider key + model, then the caller key LAST and gate on it. */
  async function seedAlias(
    alias: string,
    upstream: OpenAiUpstream,
    provider: "openai" | "anthropic" = "openai",
  ): Promise<void> {
    const pk = await seed!.createProviderKey({
      display_name: `pk-${alias}`,
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
      provider,
      adapter: provider,
    });
    await seed!.createModel({
      display_name: alias,
      provider,
      model_name: "provider-model-v1",
      provider_key_id: pk.id,
    });
    await seed!.createApiKey({ key_hash: CALLER_KEY_HASH, allowed_models: ["*"] });
    await waitConfigPropagation(async () => {
      const r = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: HEADERS.authorization },
      });
      const ok = r.status === 200;
      const body = ok ? ((await r.json()) as { data?: Array<{ id?: string }> }) : undefined;
      if (!ok) await r.text();
      return !!body?.data?.some((m) => m.id === alias);
    });
  }

  test("/v1/chat/completions: every delta of a BOM-opened, CR-framed stream reaches the caller", async (ctx) => {
