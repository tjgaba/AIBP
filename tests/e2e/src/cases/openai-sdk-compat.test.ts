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

// E2E client-compatibility check: drive the gateway through the
// official `openai` npm SDK rather than the harness's hand-rolled
// `ProxyClient`. This catches wire mismatches that bypass the internal
// shim — header normalization, retry shape, streaming chunk parsing on
// the client side, async client lifecycle. The harness's `proxy.ts`
// header comment explicitly invites this pattern; this test makes it
// real.
//
// Reference: OpenAI Node SDK source for chat completions parsing
// (https://github.com/openai/openai-node/blob/master/src/resources/chat/completions.ts)
// and the OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create).

const CALLER_PLAINTEXT = "sk-sdk-compat-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("openai SDK compat: drive gateway through real client", () => {
  let app: SpawnedApp | undefined;
  let nonStreamUpstream: OpenAiUpstream | undefined;
  let streamUpstream: OpenAiUpstream | undefined;
  let compatUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    nonStreamUpstream = await startOpenAiUpstream();
    streamUpstream = await startOpenAiUpstream({
      streamEvents: [
        '{"id":"u-1","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
        '{"id":"u-1","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}',
        '{"id":"u-1","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}',
        '{"id":"u-1","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        "[DONE]",
      ],
    });

    compatUpstream = await startOpenAiUpstream();

    app = await spawnApp({});
    const seed = new SeedClient(etcd, app.etcdPrefix);

    // Two ProviderKeys → two Models — keeps `receivedRequests` on each
    // mock unambiguous so the assertion below proves the SDK hit the
    // expected upstream rather than leaking across.
    const pkSync = await seed.createProviderKey({
      display_name: "sdk-compat-sync-pk",
      secret: "sk-mock",
      api_base: `${nonStreamUpstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: "sdk-compat-sync",
      provider: "openai",
