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

// E2E: request body edge cases. Three user journeys that prior
// coverage skipped — every existing chat-completions test sends a
// single one-message array, so the gateway's behavior on real-world
// shapes was unverified:
//
//   1. Multi-turn 10+ messages — long conversation history with
//      system/user/assistant interleave must reach the upstream
//      byte-for-byte. A regression that truncated, dropped, or
//      reordered messages would silently lose context for every
//      conversational caller.
//
//   2. Body exceeds the configured size limit — caller must see
//      RFC 9110 §15.5.14 `413 Content Too Large`, NOT a 500 or
//      `ECONNRESET` from a mid-write socket close (which is
//      indistinguishable from a network failure or a gateway
//      crash). The gateway's `request_body_limit_bytes` is set to
//      10 MiB by the harness (matching production default).
//
//   3. Empty `messages: []` — OpenAI Chat Completions spec requires
//      a non-empty messages array. Gateway must reject with a
//      4xx error envelope, NOT 500 / panic / hang.
//
// References:
// - OpenAI Chat Completions API spec
//   <https://platform.openai.com/docs/api-reference/chat/create>
// - OpenAI error envelope spec
//   <https://platform.openai.com/docs/guides/error-codes/api-errors>
// - RFC 9110 §15.5.14 "413 Content Too Large"
//   <https://datatracker.ietf.org/doc/html/rfc9110#section-15.5.14>

const CALLER_PLAINTEXT = "sk-body-edges-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** An access-log line for a `/v1/completions` request the gateway refused. */
const isRefusal = (line: string): boolean =>
  line.includes("proxy request completed") &&
  line.includes('path="/v1/completions"') &&
  line.includes("status_code=413");

const countRefusals = (output: string): number =>
  output.split("\n").filter(isRefusal).length;

describe("body edges e2e: multi-turn, oversize body, empty messages", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    // `info` so the oversize case can assert on the access-log line the
    // gateway emits for the request it refuses.
    app = await spawnApp({ logLevel: "info" });
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "body-edges-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "body-edges",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: ["body-edges"],
    });

    // Confirm propagation with a one-message happy-path call so
    // the downstream tests run against a fully-loaded snapshot.
    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });
    await waitConfigPropagation(async () => {
      try {
        const r = await client.chat.completions.create({
          model: "body-edges",
          messages: [{ role: "user", content: "ready-probe" }],
        });
        return r.choices[0]?.message.role === "assistant";
      } catch {
        return false;
      }
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
  });

  test("multi-turn: 12-message history (system + 5×user/assistant + final user) reaches upstream byte-for-byte", async (ctx) => {
    if (!etcdReachable || !app || !upstream) {
      ctx.skip();
      return;
    }

    // Realistic conversation shape: system primer + 5 turns of
    // back-and-forth + final user query awaiting response. Caller
    // SDKs build histories like this all the time.
    const history = [
      { role: "system" as const, content: "You are a helpful assistant." },
      { role: "user" as const, content: "Hi, what's 2+2?" },
      { role: "assistant" as const, content: "It's 4." },
      { role: "user" as const, content: "What about 3+3?" },
      { role: "assistant" as const, content: "That's 6." },
      { role: "user" as const, content: "Now 4+4?" },
      { role: "assistant" as const, content: "Eight." },
      { role: "user" as const, content: "And 5+5?" },
      { role: "assistant" as const, content: "Ten." },
      { role: "user" as const, content: "Last one: 6+6?" },
      { role: "assistant" as const, content: "Twelve." },
      { role: "user" as const, content: "Thanks. Now summarise." },
    ];

    const client = new OpenAI({
      apiKey: CALLER_PLAINTEXT,
      baseURL: `${app.proxyUrl}/v1`,
      maxRetries: 0,
    });

    const baseline = upstream.receivedRequests.length;
    const completion = await client.chat.completions.create({
      model: "body-edges",
      messages: history,
    });

    // Caller-side: 200 success with assistant role.
    expect(completion.choices[0]?.message.role).toBe("assistant");

    // Upstream-side: every message reached the upstream with role
    // and content intact. A regression that truncated to the last
    // message (or dropped the system primer) would fail here.
    const testCalls = upstream.receivedRequests
      .slice(baseline)
      .filter((r) => r.path === "/v1/chat/completions");
    expect(testCalls).toHaveLength(1);
    const sentBody = JSON.parse(testCalls[0]!.body) as {
      model?: string;
      messages?: Array<{ role?: string; content?: string }>;
    };
    // Gateway must translate the caller's display name into the
    // upstream-supplied model_name. A regression that forwarded the
    // caller's name to the upstream would 4xx in production
    // (upstream doesn't recognise "body-edges") but pass against a
