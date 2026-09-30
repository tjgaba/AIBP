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

// E2E: precise token-usage pass-through. The mock upstream returns a
// canned `usage` block (`prompt_tokens: 5`, `completion_tokens: 3`,
// `total_tokens: 8`); the OpenAI SDK client must surface those exact
// numbers to the caller, byte-for-byte. Existing sdk-compat case
// only asserts `total_tokens > 0`, which would still pass under a
// regression that synthesized different counts.
//
// This is the wire foundation that downstream usage-tracking and
// billing pipelines build on — caller-visible usage MUST equal what
// the upstream actually billed for.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for
// the `usage` object shape (prompt_tokens / completion_tokens /
// total_tokens).

const CALLER_PLAINTEXT = "sk-tu-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Test owns its fixture: explicit `nonStreamBody` below pins the
// numbers the upstream emits, so any silent change to the harness
// default cannot make this test pass on a regressed gateway.
const EXPECTED_PROMPT_TOKENS = 5;
const EXPECTED_COMPLETION_TOKENS = 3;
const EXPECTED_TOTAL_TOKENS = 8;

describe("token usage e2e: upstream usage block reaches client byte-for-byte", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
