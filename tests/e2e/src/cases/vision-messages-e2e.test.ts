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

// E2E: vision messages (image_url content blocks).
//
// Per OpenAI's chat completions spec — when a message's `content`
// is an array of typed blocks (`{type:"text",...}`,
// `{type:"image_url", image_url: {url:"data:image/png;base64,..."}}`),
// the gateway must forward the structured content array to the
// upstream byte-for-byte. The base64 payload, the wrapping object
// shape, and the order of `content[]` entries are all part of the
// caller's contract.
//
// Reference:
//   - OpenAI vision API:
//     <https://platform.openai.com/docs/guides/vision>
//   - chat.completions.create(messages: ChatCompletionMessageParam[])
//     `content` parameter: string | ContentPart[]
//
// One contract pinned here:
//
//   - The gateway preserves vision-shape `content` arrays end-to-end
//     when proxying chat completions. Concretely, the upstream
//     receives a `messages[0].content` whose JSON serialization is
//     deeply equal to what the OpenAI Node SDK constructed from the
//     caller's input (text part + image_url part with the exact
//     base64 data URL).
//
// Why this matters: vision is a shipped feature surface today
// (per docs/api-proxy.md §4.2) but has zero e2e coverage. A
// regression that stripped image_url blocks (treating them as
// non-text), rewrote the data URL, or reordered content parts
// would silently degrade vision callers without surfacing in
// any existing test.

const CALLER_PLAINTEXT = "sk-vision-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// 1×1 transparent PNG, base64-encoded. Small enough that the test
// fixture is human-inspectable; not so small that an accidental
// substring match could pass off as a full-payload preserve.
const PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
const DATA_URL = `data:image/png;base64,${PNG_BASE64}`;
const TEXT_PROMPT = "What's in this image?";

const NON_STREAM_BODY = {
  id: "chatcmpl-vision-1",
  object: "chat.completion",
  created: Math.floor(Date.now() / 1000),
  model: "gpt-4o-mini",
  choices: [
