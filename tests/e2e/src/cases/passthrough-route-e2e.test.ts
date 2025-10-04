import { createHash } from "node:crypto";
import { connect } from "node:net";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { harnessRequest } from "../harness/http.js";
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
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: explicit PassthroughRoute resources — the successor of the removed
// implicit `/passthrough/{provider}/*rest` tunnel. A route binds a gateway
// entry (path prefix and/or inbound Host) to ONE upstream target with its
// own auth mode and credential handling, so there is no implicit
// provider→Model credential borrowing (AIBP-Cloud#1127) and the caller's
// own upstream credential can be forwarded verbatim (AIBP-Cloud#1312).
//
// Journeys pinned here:
//
//   1. Migration shape: an inject-mode route claiming the old
//      `/passthrough/openai` prefix serves the old URL unchanged —
//      including the #164 double-/v1 dedup and Bearer injection.
//   2. Anthropic inject shape: `x-api-key` + `anthropic-version`, never
//      a Bearer alongside (#166).
//   3. An unclaimed path in the namespace is an ordinary 404 miss
//      for any unclaimed `/passthrough/*` path.
//   4. Forward-proxy BYO: a host-matched route with
//      `credential_mode: forward_client` + `auth_mode: header_key`
//      forwards the caller's own Authorization verbatim and strips the
//      gateway's side-channel key header — even when the path collides
//      with a typed gateway route (`/v1/chat/completions`).
//   5. `auth_mode: anonymous` binds traffic to the configured principal,
//      gated by `source_cidrs` (real TCP, so 127.0.0.1 resolves).
//   6. SSE relay: a streaming upstream is forwarded as SSE with the
//      frames intact.
//   7. Envelope auto-detection: a route has NO protocol/streaming
//      configuration — usage extraction follows the request body's own
//      envelope (chat buffered, Responses streamed) and a non-LLM
//      exchange is never probed for phantom usage.

const CALLER_PLAINTEXT = "sk-ptr-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const CRED_PLAINTEXT = "sk-ptr-e2e-cred";
const CRED_KEY_HASH = createHash("sha256").update(CRED_PLAINTEXT).digest("hex");
const STREAM_LIMITED_PLAINTEXT = "sk-ptr-e2e-stream-limit";
const STREAM_LIMITED_KEY_HASH = createHash("sha256")
  .update(STREAM_LIMITED_PLAINTEXT)
  .digest("hex");
const STREAM_TIMEOUT_PLAINTEXT = "sk-ptr-e2e-stream-timeout";
const STREAM_TIMEOUT_KEY_HASH = createHash("sha256")
  .update(STREAM_TIMEOUT_PLAINTEXT)
  .digest("hex");
const STREAM_RAW_CHUNK_PLAINTEXT = "sk-ptr-e2e-stream-raw-chunk";
const STREAM_RAW_CHUNK_KEY_HASH = createHash("sha256")
  .update(STREAM_RAW_CHUNK_PLAINTEXT)
  .digest("hex");

/**
 * Send an HTTP/1.1 request line without a URL client parsing or normalizing
 * its path. This pins the route boundary against the bytes a proxy receives.
 */
function rawHttpStatus(proxyUrl: string, path: string): Promise<number> {
  const target = new URL(proxyUrl);
  const port = Number(target.port || "80");

  return new Promise<number>((resolve, reject) => {
    const socket = connect({ host: target.hostname, port });
    let response = "";
    let settled = false;
    const timeout = setTimeout(
      () => finish(new Error(`timed out waiting for raw HTTP response to ${path}`)),
      5_000,
    );

    function finish(result: number | Error): void {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      socket.destroy();
      if (result instanceof Error) reject(result);
      else resolve(result);
    }

    socket.once("connect", () => {
      socket.write(
        [
          `GET ${path} HTTP/1.1`,
          `Host: ${target.host}`,
          `Authorization: Bearer ${CALLER_PLAINTEXT}`,
          "Connection: close",
          "",
          "",
        ].join("\r\n"),
      );
    });
    socket.on("data", (chunk: Buffer) => {
      response += chunk.toString("utf8");
      const status = /^HTTP\/1\.[01] (\d{3})\b/.exec(response);
      if (status) finish(Number(status[1]));
    });
    socket.once("error", (error) => finish(error));
  });
}

describe("passthrough-route e2e: explicit routes, BYO credentials, unclaimed paths", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  const upstreams: OpenAiUpstream[] = [];
  const otlps: MockOtlp[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["*"],
      allowed_routes: ["*"],
    });
  });

  afterAll(async () => {
    await app?.exit();
    await Promise.all(upstreams.map((u) => u.close()));
    await Promise.all(otlps.map((o) => o.close()));
  });

  test("inject route on the legacy prefix: /v1 dedup, verbatim body, Bearer injection", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "file-ptr-openai-01",
        object: "file",
        purpose: "batch",
      },
    });
    upstreams.push(upstream);

    const pk = await seed.createProviderKey({
      display_name: "ptr-openai-pk",
      secret: "sk-mock",
      api_base: "http://unused-on-routes",
    });
    // The migration shape from the removed implicit tunnel: the route
    // claims the old `/passthrough/openai` prefix, the target carries
    // the `/v1` suffix like the old api_base docs example — callers
    // keep their old URLs byte-for-byte.
    await seed.createPassthroughRoute({
      name: "ptr-openai-tunnel",
      path_prefix: "/passthrough/openai",
      target_url: `${upstream.baseUrl}/v1`,
      provider_key_id: pk.id,
    });

    const headers = {
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    };

    await waitConfigPropagation(async () => {
      try {
        const r = await fetch(`${app!.proxyUrl}/passthrough/openai/v1/files`, {
          method: "POST",
          headers,
          body: JSON.stringify({ purpose: "batch" }),
        });
        if (r.status !== 200) {
          await r.text();
          return false;
        }
        const j = (await r.json()) as { object?: unknown };
        return j.object === "file";
      } catch {
        return false;
      }
    });

    const baseline = upstream.receivedRequests.length;
    const res = await fetch(`${app.proxyUrl}/passthrough/openai/v1/files?limit=3`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        purpose: "batch",
        arbitrary_unknown_field: "must-pass-through-untouched",
      }),
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { id?: unknown };
    expect(body.id).toBe("file-ptr-openai-01");

    const calls = upstream.receivedRequests.slice(baseline);
    // #164 dedup carried over: `/v1` target tail + `v1/...` remainder →
    // one `/v1`, and the query string survives.
    expect(calls.filter((r) => r.path.startsWith("/v1/v1/"))).toHaveLength(0);
    const hit = calls.find((r) => r.path === "/v1/files?limit=3");
    expect(hit).toBeDefined();
    // Inject mode: the ProviderKey secret rides upstream; the caller's
    // gateway key does not.
    expect(hit?.headers["authorization"]).toBe("Bearer sk-mock");
    expect(JSON.parse(hit!.body) as Record<string, unknown>).toMatchObject({
      arbitrary_unknown_field: "must-pass-through-untouched",
    });
  });

  test("gateway_key credential reads like /v1: case-insensitive Bearer, no fall-through", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }

    const upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "chatcmpl-ptr-cred",
        object: "chat.completion",
        created: 0,
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: "ok" },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      },
    });
    upstreams.push(upstream);
    const pk = await seed.createProviderKey({
      display_name: "ptr-cred-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "ptr-cred-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createPassthroughRoute({
      name: "ptr-cred-tunnel",
      path_prefix: "/passthrough/ptr-cred",
      target_url: `${upstream.baseUrl}/v1`,
      provider_key_id: pk.id,
    });
    // Seeded last: its authenticating implies the model and route landed.
    await seed.createApiKey({
      key_hash: CRED_KEY_HASH,
      allowed_models: ["*"],
      allowed_routes: ["*"],
    });
    const probe = new ProxyClient(app.proxyUrl, CRED_PLAINTEXT);
    await waitConfigPropagation(async () => (await probe.listModels()).status === 200);

    const chat = (path: string, headers: Record<string, string>) =>
      fetch(`${app!.proxyUrl}${path}`, {
        method: "POST",
        headers: { ...headers, "content-type": "application/json" },
        body: JSON.stringify({
          model: "ptr-cred-model",
          messages: [{ role: "user", content: "hi" }],
        }),
      });
    const ROUTE = "/passthrough/ptr-cred/chat/completions";
    const V1 = "/v1/chat/completions";

    // RFC 7235: the auth scheme name is case-insensitive; the key is not.
    for (const path of [ROUTE, V1]) {
      for (const scheme of ["Bearer", "bearer", "BEARER"]) {
        const res = await chat(path, { authorization: `${scheme} ${CRED_PLAINTEXT}` });
        expect(res.status, `${path} with ${scheme}`).toBe(200);
        await res.text();
      }
      const upper = await chat(path, {
        authorization: `Bearer ${CRED_PLAINTEXT.toUpperCase()}`,
      });
      expect(upper.status, `${path} with an upper-cased key`).toBe(401);
      await upper.text();
    }

    // A present but unusable Authorization is a 401 naming it, never a
    // fall-through to a valid x-api-key — on the route as on /v1.
    for (const path of [ROUTE, V1]) {
      for (const authorization of ["Basic dXNlcjpwdw==", "Bearer"]) {
        const res = await chat(path, { authorization, "x-api-key": CRED_PLAINTEXT });
        expect(res.status, `${path} with ${authorization}`).toBe(401);
        const body = (await res.json()) as { error?: { message?: string } };
        expect(body.error?.message).toBe("missing or malformed Authorization header");
      }
    }

    // The migration path: the gateway key in x-aibp-api-key leaves
    // Authorization to whatever the caller needs it for.
    const migrated = await chat(ROUTE, {
      "x-aibp-api-key": CRED_PLAINTEXT,
      authorization: "Basic dXNlcjpwdw==",
    });
    expect(migrated.status).toBe(200);
    await migrated.text();
  });

  test("anthropic inject shape: x-api-key + anthropic-version, no Bearer", async (ctx) => {
    if (!etcdReachable || !app || !seed) {
      ctx.skip();
      return;
    }
