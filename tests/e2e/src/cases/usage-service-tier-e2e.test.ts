import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: the usage event records the service tier the UPSTREAM RESPONSE says
// it served the request on (`service_tier`, exported to OTLP as
// `aibp.service_tier`), verbatim and never derived from the request:
//
// - OpenAI-shape upstreams: the response's top-level `service_tier`, on
//   chat completions (non-streamed and streamed) and native Responses.
// - Anthropic `/v1/messages`: `usage.speed` when it is not "standard",
//   otherwise `usage.service_tier`.
// - An upstream that reports nothing leaves the field absent.
// - A configured passthrough route records it under the same rule for the
//   protocol it meters, buffered and streamed.
//
// And the client-visible bodies report the served tier, not the requested
// one: a chat completion carries the OpenAI-shape upstream's own
// `service_tier`, and a Responses object bridged onto a chat upstream
// reports that upstream's tier, or "default" when it sent none.
//
// References:
// - https://platform.openai.com/docs/api-reference/chat/object#chat/object-service_tier
// - https://platform.openai.com/docs/api-reference/responses/object#responses/object-service_tier
// - https://platform.claude.com/docs/en/api/service-tiers
// - https://platform.claude.com/docs/en/build-with-claude/fast-mode

const CALLER = "sk-usage-service-tier-caller";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");

const CREDENTIAL_REF = "e2e";
const SLS_PROJECT = "service-tier-proj";
const LOGSTORE = "service-tier-store";

const CHAT = "tier-chat";
const CHAT_STREAM = "tier-chat-stream";
const CHAT_NONE = "tier-chat-none";
const RESP = "tier-responses";
const RESP_STREAM = "tier-responses-stream";
const MSG_FAST = "tier-messages-fast";
const MSG_TIER = "tier-messages-tier";
const MSG_STREAM = "tier-messages-stream";
const BRIDGE = "tier-bridge";
const BRIDGE_NONE = "tier-bridge-none";
const BRIDGE_STREAM = "tier-bridge-stream";
const ROUTE_CHAT = "tier-route-chat";
const ROUTE_MSG_STREAM = "tier-route-messages-stream";

function chatBody(tier?: string): Record<string, unknown> {
  return {
    id: "chatcmpl-tier",
    object: "chat.completion",
    created: 1_700_000_000,
    model: "gpt-4o-mini",
    choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
    usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
    ...(tier === undefined ? {} : { service_tier: tier }),
  };
}

function chatStream(tier: string): string[] {
  const chunk = (json: Record<string, unknown>) =>
    JSON.stringify({
      id: "chatcmpl-tier-stream",
      object: "chat.completion.chunk",
      created: 1_700_000_000,
      model: "gpt-4o-mini",
      service_tier: tier,
      ...json,
    });
  return [
    chunk({ choices: [{ index: 0, delta: { role: "assistant", content: "hi" }, finish_reason: null }] }),
    chunk({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }),
    chunk({ choices: [], usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 } }),
    "[DONE]",
  ];
}

function responsesObject(tier: string, status: string, withUsage: boolean): Record<string, unknown> {
  return {
    id: "resp_tier",
    object: "response",
