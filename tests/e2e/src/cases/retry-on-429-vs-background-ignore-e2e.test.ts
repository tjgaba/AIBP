import { createHash } from "node:crypto";
import OpenAI from "openai";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  AdminClient,
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

const CALLER_PLAINTEXT = "sk-retry-429-vs-bg-ignore";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("retry_on_429 vs background ignore e2e", () => {
  let app: SpawnedApp | undefined;
  let admin: AdminClient | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  let rateLimitedUpstream: OpenAiUpstream | undefined;
  let fallbackUpstream: OpenAiUpstream | undefined;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    rateLimitedUpstream = await startOpenAiUpstream({
      scriptedResponses: [
        {
          status: 429,
          errorBody: { error: { message: "background ignore", type: "rate_limit_error" } },
        },
        {
          status: 429,
          errorBody: { error: { message: "request path 429", type: "rate_limit_error" } },
        },
        {
