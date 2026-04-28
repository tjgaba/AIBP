import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// An OpenAI-compatible upstream may answer a non-streamed chat completion
// with `message.content` as an array of parts rather than a string (Mistral,
// Databricks). Whatever protocol the caller speaks, the answer's text must
// reach it, and must reach the content-capturing exporters too.

const CALLER_PLAINTEXT = "sk-array-content-answer";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const HEADERS = {
  authorization: `Bearer ${CALLER_PLAINTEXT}`,
  "content-type": "application/json",
};

const ANSWER = "Paris is the capital of France.";
// Long enough that the capture cap below cuts it, so the exporter reports
// the answer as flat text instead of as a structured message.
const LONG_ANSWER = "array-answer-".repeat(30);
const CONTENT_MAX_BYTES = 128;

const arrayReply = (text: string) => ({
  id: "chatcmpl-array",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "magistral-medium",
  choices: [
    {
      index: 0,
      // Split across two text parts: the answer is their concatenation.
      message: {
        role: "assistant",
        content: [
          { type: "text", text: text.slice(0, 10) },
          { type: "text", text: text.slice(10) },
        ],
      },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 7, completion_tokens: 8, total_tokens: 15 },
});

// Reasoning answered as content parts, in the two documented shapes:
// Mistral's thinking chunk (a list of text chunks) and Databricks' reasoning
// block (a list of summary_text entries).
const THINKING = "The user asks for the capital of France, which is Paris.";
const REASONING_PARTS = {
  mistral: { type: "thinking", thinking: [{ type: "text", text: THINKING }] },
  databricks: { type: "reasoning", summary: [{ type: "summary_text", text: THINKING, signature: "sig" }] },
} as const;

const reasoningReply = (part: unknown, withUsage = true) => ({
  id: "chatcmpl-reasoning",
  object: "chat.completion",
  created: 1_700_000_000,
  model: "magistral-medium",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: [part, { type: "text", text: ANSWER }] },
      finish_reason: "stop",
    },
  ],
  ...(withUsage ? { usage: { prompt_tokens: 7, completion_tokens: 30, total_tokens: 37 } } : {}),
});

// Long enough that its tokens dominate the estimate of an answer that
// reports no usage.
const LONG_THINKING = "Considering every European capital in turn before settling on one. ".repeat(20);

interface OtlpReceiver {
  url: string;
  spanAttrs: Array<Record<string, string>>;
  errors: string[];
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spanAttrs: Array<Record<string, string>> = [];
  const errors: string[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      try {
        const body = JSON.parse(raw);
        for (const rs of body.resourceSpans ?? []) {
          for (const ss of rs.scopeSpans ?? []) {
            for (const span of ss.spans ?? []) {
