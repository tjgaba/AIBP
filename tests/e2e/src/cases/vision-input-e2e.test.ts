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

// E2E: vision input pass-through on the OpenAI-native path.
// Multimodal callers attach images to chat completions via the
// OpenAI `messages[].content` array of typed content blocks per
// <https://platform.openai.com/docs/guides/vision>. When the
// resolved Model's provider is OpenAI (native, no translation),
// the gateway must forward the content array byte-for-byte to the
// upstream — including both `image_url` blocks (URL form) and
// `text` blocks interleaved.
//
// Two shapes pinned:
//
//   1. Image-URL form — `image_url: { url: "https://..." }`
//   2. Base64 data-URL form — `image_url: { url: "data:image/png;base64,..." }`
//
// Both are documented in OpenAI's vision guide as accepted forms.
// A regression that re-encoded, re-shaped, or dropped the
// content-block array would break every multimodal caller.
//
// Cross-provider vision translation (caller's image_url →
// Anthropic image content block) is a known gap: the translation path
// keeps only the text and silently skips non-text blocks. It is
// documented for users under "Cross-Provider Content Limitations" in the
// provider-compatibility reference, and is out of scope for this test —
// the OpenAI-native path is the most-used vision path and a regression
// there breaks the largest callers.
//
// References:
// - OpenAI Vision guide
//   <https://platform.openai.com/docs/guides/vision>
// - OpenAI Chat Completions content-block spec
//   <https://platform.openai.com/docs/api-reference/chat/create#chat-create-messages>

const CALLER_PLAINTEXT = "sk-vision-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Tiny 1×1 transparent PNG, base64-encoded. Works as a real
// data-URL the SDK will accept; small enough to keep the test
// fixture compact.
const TINY_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkAAIAAAoAAv/lxKUAAAAASUVORK5CYII=";
const TINY_PNG_DATA_URL = `data:image/png;base64,${TINY_PNG_BASE64}`;
const REMOTE_IMAGE_URL = "https://example.com/test-image.jpg";

describe("vision input e2e: OpenAI-native image content blocks pass through to upstream", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream({
      nonStreamBody: {
        id: "cmpl-vision",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: "gpt-4o-mini",
        choices: [
          {
            index: 0,
            message: {
              role: "assistant",
              content: "I see a 1x1 transparent pixel.",
            },
            finish_reason: "stop",
          },
        ],
        usage: { prompt_tokens: 12, completion_tokens: 7, total_tokens: 19 },
      },
    });
    app = await spawnApp();
