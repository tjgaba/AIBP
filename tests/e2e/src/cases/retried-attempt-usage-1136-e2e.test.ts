import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  slsLogsFor,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import type { OpenAiUpstreamOptions, OpenAiUpstreamStep } from "../harness/upstream-openai.js";

// E2E for AIBP-Cloud#1136: a request whose first attempt ends in a 504 and
// whose same-target retry succeeds must leave BOTH attempts in the usage
// export, under the one request id — the failed attempt with its 504, the
// retry with its 200. Driven for both shapes of 504: one the upstream
// answers itself, and one the gateway raises when the upstream outlives the
// model's timeout. Observed through the SLS exporter, which receives the
// usage rows as the control plane does, and in the plain log, whose
// failed-attempt line must carry the same request id even at `warn`.

const CALLER_PLAINTEXT = "sk-retried-attempt-1136";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const CREDENTIAL_REF = "mock";
const LOGSTORE = "retried-attempt-store";

// Long enough past the model's timeout that the gateway gives up first.
const TIMEOUT_MS = 400;
const SLOW_MS = 2_500;

const CHAT_BODY = {
  id: "chatcmpl-1136",
  object: "chat.completion",
  created: 1,
  model: "upstream-echo",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
};
const CHAT_STREAM = [
  JSON.stringify({
    id: "chatcmpl-1136",
    object: "chat.completion.chunk",
    model: "upstream-echo",
    choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: null }],
  }),
  JSON.stringify({
    id: "chatcmpl-1136",
    object: "chat.completion.chunk",
    model: "upstream-echo",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 },
  }),
  "[DONE]",
];
const ANTHROPIC_BODY = {
  id: "msg_1136",
  type: "message",
  role: "assistant",
  model: "claude-3-5-haiku-20241022",
