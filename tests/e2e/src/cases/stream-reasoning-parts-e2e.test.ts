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
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// An OpenAI-compatible upstream may stream a delta whose `content` is an
// array of parts, reasoning parts among them (Mistral's `thinking`,
// Databricks' `reasoning`). The upstream generated and billed that
// reasoning, so a streaming caller must receive it in its own protocol's
// reasoning slot, in the order it was streamed — as it does reasoning that
// arrives in `delta.reasoning_content`.

const CALLER_PLAINTEXT = "sk-stream-reasoning-parts";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

const THINK_A = "The user asks for the capital of France. ";
const THINK_B = "That is Paris.";
const THINKING = THINK_A + THINK_B;
const ANSWER_A = "Paris is the capital ";
const ANSWER_B = "of France.";
const ANSWER = ANSWER_A + ANSWER_B;

type Shape = "mistral" | "databricks";

// The two documented shapes; the second fragment of each is signed.
const reasoningPart = (shape: Shape, text: string, signature?: string) =>
  shape === "mistral"
    ? { type: "thinking", thinking: [{ type: "text", text }], ...(signature ? { signature } : {}) }
    : {
        type: "reasoning",
        summary: [{ type: "summary_text", text, ...(signature ? { signature } : {}) }],
      };

const frame = (choice: Record<string, unknown>) =>
  JSON.stringify({
    id: "chatcmpl-parts",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "magistral-medium",
    choices: [{ index: 0, finish_reason: null, ...choice }],
  });

const USAGE_FRAME = JSON.stringify({
  id: "chatcmpl-parts",
  object: "chat.completion.chunk",
  created: 1_700_000_000,
  model: "magistral-medium",
  choices: [],
  usage: { prompt_tokens: 9, completion_tokens: 30, total_tokens: 39 },
});

// Reasoning over two frames, the second of which also starts the answer.
const partsStream = (shape: Shape) => [
  frame({ delta: { role: "assistant", content: [reasoningPart(shape, THINK_A)] } }),
  frame({ delta: { content: [reasoningPart(shape, THINK_B, "sig-b"), { type: "text", text: ANSWER_A }] } }),
  frame({ delta: { content: [{ type: "text", text: ANSWER_B }] }, finish_reason: "stop" }),
  USAGE_FRAME,
  "[DONE]",
];

// One delta whose parts put reasoning between two stretches of text.
const INTERLEAVED_STREAM = [
  frame({
    delta: {
      role: "assistant",
      content: [
        { type: "text", text: "Let me check. " },
        reasoningPart("mistral", "Checking the atlas."),
        { type: "text", text: "Paris." },
      ],
    },
    finish_reason: "stop",
  }),
  USAGE_FRAME,
  "[DONE]",
];

// Long enough that its tokens dominate the estimate of a stream that
// reports no usage; the answer text alone is a handful of tokens.
const LONG_THINKING = "Considering every European capital in turn before settling on one. ".repeat(20);
const NO_USAGE_STREAM = [
  frame({ delta: { role: "assistant", content: [reasoningPart("mistral", LONG_THINKING)] } }),
  frame({ delta: { content: [{ type: "text", text: "Paris." }] }, finish_reason: "stop" }),
  "[DONE]",
];

async function stream(app: SpawnedApp, path: string, body: Record<string, unknown>): Promise<string> {
  const res = await fetch(`${app.proxyUrl}${path}`, {
    method: "POST",
    headers: HEADERS,
    body: JSON.stringify({ ...body, stream: true }),
  });
  const text = await res.text();
  expect(res.status, text).toBe(200);
  return text;
}

const chatBody = (model: string, prompt = "What is the capital of France?") => ({
  model,
  messages: [{ role: "user", content: prompt }],
});
