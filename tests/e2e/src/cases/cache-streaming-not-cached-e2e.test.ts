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

// E2E: streaming responses are NEVER cached, regardless of policy.
//
// Per `docs/api-proxy.md` §3 (PR #191) the `x-aibp-cache` response
// header is "Absent for streaming responses." Per §4.2, only
// non-streaming requests participate in the cache layer. This is
// the published product contract — there is no terminal value to
// store on a stream, and replaying a partial event sequence would
// break SSE consumers downstream.
//
// Closes #151 C4.3 — cache-policy-e2e and cache-scenarios-e2e both
// only cover the non-streaming path; the "streaming bypass" half
// of the contract was never pinned.
//
// Two contracts pinned in one test:
//
//   1. Two identical streaming requests both dispatch upstream
//      (count grows by 2), AND neither response carries an
//      `x-aibp-cache` header — bypass is silent, not a `miss` or
//      `disabled` label.
//
//   2. Sanity: with the SAME CachePolicy in scope, a non-streaming
//      request still hits the cache normally (header=miss on
//      first, hit on second). Confirms the policy is loaded and
//      caching is on — the streaming bypass is not "no policy at
//      all".
//
// Reference: docs/api-proxy.md §3 (header rules) and §4.2
// (fingerprint contents + non-streaming-only).

const CALLER_PLAINTEXT = "sk-stream-nocache-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const STREAM_PROMPT = "stream-nocache-prompt";
const NON_STREAM_PROMPT = "non-stream-prompt";

// Minimal SSE event sequence — three role/content/done frames plus
// the terminal `[DONE]` sentinel. Mirrors the shape used in
// cross-provider-matrix-e2e streaming branch.
const SSE_EVENTS = [
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}',
  '{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
  "[DONE]",
];

describe("cache streaming bypass e2e: streaming responses are never cached", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // Mock dispatches by config: when streamEvents is configured,
    // it always returns SSE. So requests on the stream Model see
    // SSE; the non-stream Model uses a separate mock with only
    // nonStreamBody. Two upstreams, two ProviderKeys, two Models
    // — keeps the receivedRequests counts unambiguous per path.
    const streamMock = await startOpenAiUpstream({
      streamEvents: SSE_EVENTS,
    });
    const nonStreamMock = await startOpenAiUpstream();
    upstream = streamMock; // primary handle for the streaming side
    // Stash the second mock so afterAll closes it.
    (upstream as unknown as { _second?: OpenAiUpstream })._second =
      nonStreamMock;

    app = await spawnApp({ exposeDebugHeaders: true });
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pkStream = await seed.createProviderKey({
      display_name: "stream-nocache-stream-pk",
      secret: "sk-mock",
      api_base: `${streamMock.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "stream-nocache-stream-model",
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pkStream.id,
    });

    const pkNon = await seed.createProviderKey({
