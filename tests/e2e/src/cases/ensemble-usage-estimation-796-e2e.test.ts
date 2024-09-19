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
import { lz4DecompressBlock, startMockSls, type MockSls } from "../harness/sls-mock.js";

// E2E for api7/aibp#796 (follow-up to AIBP-Cloud#1074): the non-streaming
// ensemble sub-call events (every panel member + the judge) must run through
// the token-estimation fallback, and so must the panel members on the
// streaming path (the judge there was already wired by #794). With a
// usage-less backend, each sub-call event previously recorded silent zeros;
// now each is locally counted (prompt from the sub-call's own request,
// completion from its answer text) and flagged `usage_estimated`.
//
// Observable contract: an ensemble fans out to one usage event per sub-call
// (attempt_kind "panel" x N, then "judge"), all sharing the request_id and
// carrying the ensemble model as requested_model. They are telemetry-only
// (usage sink -> SLS), so the metadata_only SLS exporter is the wire we
// assert on: a `usage_estimated` marker appears once per flagged record
// (serialized only when true) and each sub-call's `attempt_model` is present.

const CALLER_PLAINTEXT = "sk-ensemble-est-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const MOCK_AK_ID = "mock-akid";
const MOCK_AK_SECRET = "mock-secret";
const SLS_PROJECT = "aibp-e2e-obs";
const META_LOGSTORE = "ens-est-meta-events";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// Non-streaming 200 with NO usage block — the relay/transit-backend shape
// that #1074 targets. Panel members are always dispatched non-streaming
// (the executor buffers them), and the non-streaming judge answers this way
// too.
const nonStreamNoUsage = (content: string) => ({
  id: "chatcmpl-ens",
  object: "chat.completion",
  created: 0,
  model: "relay-compat-x",
  choices: [
    { index: 0, message: { role: "assistant", content }, finish_reason: "stop" },
  ],
  // deliberately no `usage`
});

// Streaming judge answer with no terminal usage chunk (relay ignores the
// gateway-injected stream_options.include_usage). Deltas are the only
// completion signal → estimated from "Hello world".
const JUDGE_STREAM_NO_USAGE = [
  '{"id":"j","object":"chat.completion.chunk","model":"relay-compat-x","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
  '{"id":"j","object":"chat.completion.chunk","model":"relay-compat-x","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}',
  '{"id":"j","object":"chat.completion.chunk","model":"relay-compat-x","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}',
  '{"id":"j","object":"chat.completion.chunk","model":"relay-compat-x","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
  "[DONE]",
];

describe("ensemble usage estimation e2e (api7/aibp#796): every panel + judge sub-call is estimated and flagged when the backend omits usage", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let memberAUp: OpenAiUpstream | undefined;
  let memberBUp: OpenAiUpstream | undefined;
  let judgeNsUp: OpenAiUpstream | undefined;
  let judgeStUp: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    memberAUp = await startOpenAiUpstream({
      nonStreamBody: nonStreamNoUsage("Panel answer A"),
    });
    memberBUp = await startOpenAiUpstream({
      nonStreamBody: nonStreamNoUsage("Panel answer B"),
    });
    judgeNsUp = await startOpenAiUpstream({
      nonStreamBody: nonStreamNoUsage("Final synthesized answer"),
    });
    judgeStUp = await startOpenAiUpstream({
      streamEvents: JUDGE_STREAM_NO_USAGE,
