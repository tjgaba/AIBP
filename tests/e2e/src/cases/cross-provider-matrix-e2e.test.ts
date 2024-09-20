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

// E2E: cross-provider dispatch matrix for OpenAI-compat upstreams.
// The OpenAI / Gemini / DeepSeek provider bridges all speak the
// OpenAI wire shape upstream, so the test surface is "did the gateway
// dispatch through the right bridge for the right Provider enum?"
// rather than "did wire translation succeed?" (translation is covered
// in `anthropic-upstream-e2e.test.ts` for the Anthropic case).
//
// Existing coverage filled by other test files:
// - openai (non-stream + stream):   sdk-compat (#134)
// - anthropic non-stream:           anthropic-upstream-e2e (#141)
// - anthropic stream:                NOT YET (mock harness's `streamEvents`
//                                   only writes `data:` SSE lines, not the
//                                   `event:`/`data:` typed-event pairs that
//                                   the Anthropic streaming wire requires;
//                                   harness extension needed first).
//
// This file fills the remaining four combos: gemini and deepseek,
// each in non-streaming and streaming form. Together with the existing
// per-provider e2e cases, this nails the matrix at 4×{non,stream} = 8
// for OpenAI-compat upstreams.
//
// Reference: OpenAI Chat Completions wire format
// (https://platform.openai.com/docs/api-reference/chat/create) — both
// Gemini and DeepSeek bridges proxy this shape verbatim.

const CALLER_PLAINTEXT = "sk-matrix-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

type Provider = "google" | "deepseek";

interface MatrixCase {
  readonly provider: Provider;
  readonly upstreamModelId: string;
  readonly displayPrefix: string;
  readonly expectedContent: string;
}

const CASES: ReadonlyArray<MatrixCase> = [
  {
    provider: "google",
    upstreamModelId: "gemini-2.0-flash",
    displayPrefix: "matrix-gemini",
    expectedContent: "Hello from Gemini!",
  },
  {
    provider: "deepseek",
    upstreamModelId: "deepseek-chat",
    displayPrefix: "matrix-deepseek",
    expectedContent: "Hello from DeepSeek!",
  },
];

describe("cross-provider matrix: OpenAI-compat upstreams", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  // Each test creates its own upstream mock (per provider × streaming
  // variant). Track them so `afterAll` can close every one.
  const upstreams: OpenAiUpstream[] = [];

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);
