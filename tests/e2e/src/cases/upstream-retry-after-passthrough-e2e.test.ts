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

// E2E: when an upstream provider returns 429 with a `Retry-After`
// header, the gateway must forward BOTH the 429 status AND the
// `Retry-After` value to the client, so SDKs back off on the provider's
// actual cool-down instead of a default (#144). Before the fix the
// gateway forwarded the 429 but dropped the header.

const CALLER_PLAINTEXT = "sk-retry-after-passthrough";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("upstream 429 Retry-After passthrough e2e", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
