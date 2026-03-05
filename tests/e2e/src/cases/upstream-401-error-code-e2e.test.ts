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

// E2E: upstream 401 bad-key error envelope must preserve `error.code`
// even when the JSON body is labelled with a non-`application/json`
// Content-Type (#543).
//
// Pre-fix, the DP gated upstream error-body parsing on Content-Type.
// OpenAI's 401 `invalid_api_key` path (and edge/proxy layers fronting
// some upstreams) return the JSON error body with a non-JSON
// Content-Type, so the DP skipped the parse — dumping the raw body
// into `message` and emitting an EMPTY `error.code`. Customer SDKs
// that branch on `error.code === "invalid_api_key"` to decide whether
// to refresh credentials couldn't classify the error.
//
// This drives a real /v1/chat/completions through the DP against a
// mock upstream that returns the canonical OpenAI 401 body with a
// `text/plain` Content-Type, and asserts the client-visible envelope
// still carries `code: "invalid_api_key"`.
//
// References:
// - OpenAI error envelope: https://platform.openai.com/docs/guides/error-codes/api-errors
// - Issue: api7/AIBP-Cloud#543

const CALLER_PLAINTEXT = "sk-401-code-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const OPENAI_401_BODY = {
  error: {
    message:
      "Incorrect API key provided: sk-inval***c66a. You can find your API key at https://platform.openai.com/account/api-keys.",
    type: "invalid_request_error",
    code: "invalid_api_key",
    param: null,
  },
};

describe("upstream 401 error.code preserved across Content-Type (#543)", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
