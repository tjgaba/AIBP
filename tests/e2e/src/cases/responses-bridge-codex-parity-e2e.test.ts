import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import type { OpenAiUpstreamOptions } from "../harness/upstream-openai.js";

// E2E for the `/v1/responses` → chat-completions bridge as an agent client
// (the Codex CLI) drives it against a non-OpenAI model.
//
// Five contracts.
//
// 1. Every Response object carries the full top-level field set the
//    Responses API defines — the non-streaming body and the `response` of
//    every lifecycle event — echoing the request's own settings. It used to
//    carry seven keys, so a client validating the object rejected it.
//
// 2. A stream that fails part-way ends with the flat `error` event AND a
//    `response.failed` carrying `error.code` / `error.message`. With only
//    the flat event, a client that does not read it saw a dropped
//    connection and retried the turn without ever showing why. A guardrail
//    stop reports `invalid_prompt` there, which clients do not retry. A
//    transport drop AFTER the upstream's finish reason completes normally.
//
// 3. An upstream stream that carries nothing (a bare `[DONE]`, a usage-only
//    frame) fails with a retryable code instead of completing with an empty
//    output that the client takes as a finished turn. A failure that is the
//    first thing the client receives — that one, a connection dropped before
//    the first chunk, a held-back output blocked by a guardrail — still
//    opens the stream with `response.created` and `response.in_progress`:
//    the OpenAI SDKs' `responses.stream()` helper rejects a stream that
//    does not, and its caller never sees the real error.
//
// 4. Replayed `reasoning` items reach the upstream as `reasoning_content` on
//    the assistant message they belong to. They used to be dropped.
//
// 5. `namespace` tools reach the model as flattened function tools, and a
//    call to one comes back as a `function_call` naming the sub-tool and its
//    `namespace`. They used to be dropped, so the model never saw them.
//
// The bridge is reached by declaring an EMPTY `apis` map on the provider
// key — the operator saying "this OpenAI-compatible endpoint has no
// `/v1/responses`".

const CALLER_PLAINTEXT = "sk-responses-bridge-codex-parity";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");
const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

// Every top-level member the Responses API requires of a Response object.
const RESPONSE_MEMBERS = [
  "id", "object", "created_at", "completed_at", "status", "incomplete_details",
  "model", "previous_response_id", "instructions", "output", "error", "tools",
  "tool_choice", "truncation", "parallel_tool_calls", "text", "top_p",
  "presence_penalty", "frequency_penalty", "top_logprobs", "temperature",
  "reasoning", "usage", "max_output_tokens", "max_tool_calls", "store",
  "background", "service_tier", "metadata", "safety_identifier",
  "prompt_cache_key",
];

const FORBIDDEN_OUTPUT = "forbidden-output-word";

function chunk(delta: Record<string, unknown>, finish: string | null = null, usage?: unknown): string {
  return JSON.stringify({
    id: "chatcmpl-codex-parity",
    object: "chat.completion.chunk",
    model: "relay-mini",
    choices: [{ index: 0, delta, finish_reason: finish }],
    ...(usage ? { usage } : {}),
  });
}

const USAGE = { prompt_tokens: 12, completion_tokens: 3, total_tokens: 15 };

const NAMESPACE_TOOL = {
  type: "namespace",
  name: "multi_agent_v1",
  description: "Tools for spawning and managing sub-agents.",
  tools: [
    {
      type: "function",
      name: "spawn_agent",
      description: "Spawn a sub-agent.",
      strict: false,
      parameters: {
        type: "object",
        properties: { task: { type: "string" } },
        required: ["task"],
      },
    },
  ],
};
const SHELL_TOOL = {
  type: "function",
  name: "exec_command",
  parameters: { type: "object", properties: { cmd: { type: "string" } } },
};

const SPAWN_CALL = {
  id: "call_spawn",
  type: "function",
  function: { name: "multi_agent_v1__spawn_agent", arguments: '{"task":"x"}' },
};

// Each upstream serves one canned reply; the model name selects it.
const UPSTREAMS: Record<string, OpenAiUpstreamOptions> = {
  "parity-text": {
    nonStreamBody: {
      id: "chatcmpl-text",
      object: "chat.completion",
      created: 1_700_000_000,
      model: "relay-mini",
      choices: [{ index: 0, message: { role: "assistant", content: "hello" }, finish_reason: "stop" }],
      usage: USAGE,
    },
  },
  "parity-text-stream": {
    streamEvents: [chunk({ content: "hel" }), chunk({ content: "lo" }), chunk({}, "stop", USAGE), "[DONE]"],
  },
  // Content, then the connection drops before any finish reason.
  "parity-cut-before-finish": {
    streamEvents: [chunk({ content: "half an ans" }), chunk({ content: "wer" }), chunk({}, "stop", USAGE), "[DONE]"],
    disconnectAfterEvents: 1,
    // Lets each write reach the socket before the connection is destroyed.
    eventDelayMs: 50,
  },
  // Finish reason sent, then the connection drops before usage / [DONE].
  "parity-cut-after-finish": {
    streamEvents: [chunk({ content: "whole answer" }), chunk({}, "stop"), chunk({}, null, USAGE), "[DONE]"],
    disconnectAfterEvents: 2,
    eventDelayMs: 50,
  },
  "parity-in-band-error": {
    streamEvents: [
      chunk({ content: "par" }),
      JSON.stringify({
        error: {
          message: "This model's maximum context length is 8192 tokens.",
          type: "invalid_request_error",
          code: "context_length_exceeded",
        },
      }),
    ],
  },
  "parity-empty-stream": { streamEvents: ["[DONE]"] },
  // Headers, then the connection drops before the first chunk.
  "parity-cut-before-first-chunk": {
    streamEvents: [chunk({ content: "never sent" }), chunk({}, "stop", USAGE), "[DONE]"],
    disconnectAfterEvents: 0,
    // Lets the headers reach the socket before the connection is destroyed.
    firstEventDelayMs: 50,
  },
  "parity-usage-only-stream": { streamEvents: [chunk({}, null, USAGE), "[DONE]"] },
  "parity-output-blocked": {
    streamEvents: [chunk({ content: `this carries ${FORBIDDEN_OUTPUT}` }), chunk({}, "stop", USAGE), "[DONE]"],
  },
  "parity-namespace-call": {
    nonStreamBody: {
      id: "chatcmpl-ns",
      object: "chat.completion",
      created: 1_700_000_000,
      model: "relay-mini",
      choices: [
        { index: 0, message: { role: "assistant", content: null, tool_calls: [SPAWN_CALL] }, finish_reason: "tool_calls" },
      ],
      usage: USAGE,
    },
  },
  "parity-namespace-call-stream": {
