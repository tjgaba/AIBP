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

// E2E: cache scenarios beyond the identical-prompt happy path.
// The existing cache-policy-e2e covers "identical request → hit";
// this file fills the opposing user journey:
//
//   - Different prompt → MISS — proves the cache fingerprint isn't
//     a trivial always-hit (a regression that fingerprinted on
//     anything constant would silently turn every request into a
//     hit, returning stale answers to different questions).
//
// (The "policy enabled=false → bypass" case is tracked as a
// separate test pending a product fix; see follow-up issue.)
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for
// the request/response shape; the gateway's `x-aibp-cache:
// hit|miss|disabled` response header is its own published contract
// (depended on by cp-api / dashboard `/logs`).

const CALLER_PLAINTEXT = "sk-cache-scen-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("cache scenarios e2e: different prompt → miss", () => {
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;
  // Each test owns its own upstream + Model so request-count assertions
  // are isolated across cases.
  const upstreams: OpenAiUpstream[] = [];
