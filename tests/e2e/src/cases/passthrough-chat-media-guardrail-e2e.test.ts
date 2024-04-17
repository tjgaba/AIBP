import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// A real AIBP gateway relays Chat output to a local upstream and sends its
// selected output text to a separate OpenAI Moderation-compatible peer. The
// peer records exactly what AIBP sends across the external guardrail boundary.

const CALLER = "sk-passthrough-chat-media";
const CALLER_HASH = createHash("sha256").update(CALLER).digest("hex");
const BUFFERED_IMAGE = "buffered-image-media-sentinel";
const BUFFERED_AUDIO = "buffered-audio-media-sentinel";
const BUFFERED_FILE = "buffered-file-media-sentinel";
const BUFFERED_OPAQUE = "buffered-opaque-part-sentinel";
const BUFFERED_REASONING = "buffered-reasoning-sentinel";
const BUFFERED_VISIBLE = "buffered-visible-text-sentinel";
const BUFFERED_TOOL = "buffered-tool-arguments-sentinel";
const STREAM_IMAGE = "stream-image-media-sentinel";
const STREAM_AUDIO = "stream-audio-media-sentinel";
const STREAM_FILE = "stream-file-media-sentinel";
const STREAM_OPAQUE = "stream-opaque-part-sentinel";
const STREAM_REASONING = "stream-reasoning-sentinel";
const STREAM_VISIBLE = "stream-visible-text-sentinel";
const STREAM_TOOL = "stream-tool-arguments-sentinel";
const BUFFERED_MESSAGE_REFUSAL = "buffered-message-refusal-BLOCKME";
const BUFFERED_CONTENT_REFUSAL = "buffered-content-refusal-BLOCKME";
const STREAM_REFUSAL = "stream-refusal-BLOCKME";
// `openai_moderation` uses the default whole-stream hold cap (256 KiB).
const STREAM_REFUSAL_CAP = 262_144;
const STREAM_OVERSIZED_REFUSAL = `stream-oversized-refusal-${"x".repeat(STREAM_REFUSAL_CAP + 1)}`;
const COMPLETIONS_VISIBLE = "completions-visible-text-sentinel";
const COMPLETIONS_OPAQUE = "completions-opaque-extension-sentinel";

interface ModerationSink {
  baseUrl: string;
  inputs: string[];
  close(): Promise<void>;
}

async function startModerationSink(): Promise<ModerationSink> {
  const inputs: string[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (chunk: Buffer) => (raw += chunk.toString("utf8")));
    req.on("end", () => {
      let input: string | undefined;
      try {
        const body = JSON.parse(raw) as { input?: unknown };
        if (typeof body.input === "string") {
          input = body.input;
          inputs.push(input);
        }
      } catch {
        // Reply normally so a malformed moderation request remains visible
        // through the gateway's own output-policy behavior.
      }
      const flagged = input?.includes("BLOCKME") ?? false;
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          results: [{ flagged, categories: flagged ? { refusal: true } : {} }],
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", resolve);
  });
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    inputs,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

const bufferedResponse = {
  id: "chat_media_buffered",
  object: "chat.completion",
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: [
          { type: "image_url", image_url: { url: BUFFERED_IMAGE } },
          { type: "input_audio", input_audio: { data: BUFFERED_AUDIO } },
          { type: "file", file: { file_data: BUFFERED_FILE } },
          { type: "future_media", text: BUFFERED_OPAQUE },
          { type: "text", text: BUFFERED_VISIBLE },
        ],
        reasoning_content: BUFFERED_REASONING,
        tool_calls: [
          {
            id: "call_media_buffered",
            type: "function",
            function: { name: "lookup", arguments: BUFFERED_TOOL },
          },
        ],
      },
      finish_reason: "tool_calls",
    },
  ],
};

const streamedResponse = [
  `data: ${JSON.stringify({
    id: "chat_media_stream",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [
