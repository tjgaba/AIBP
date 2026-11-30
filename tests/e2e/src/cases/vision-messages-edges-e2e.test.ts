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

// E2E: vision message edge cases beyond the single-image happy path.
//
// Companion to vision-messages-e2e (PR #192) which pinned
// {text, image_url(base64)} as a two-element content array. This
// file covers three orthogonal user journeys real callers actually
// take with the OpenAI vision API:
//
//   1. Multi-image message — `content: [text, image_url, image_url]`
//      with two distinct images. Order and per-image payloads must
//      survive end-to-end. A regression that deduplicated content
//      blocks (e.g. by hash) or coalesced same-type entries would
//      ship a wrong upstream request.
//
//   2. `detail` parameter forwarded — OpenAI vision exposes a
//      `detail: "low" | "high" | "auto"` field per image, which
//      controls the upstream's resize policy and feeds directly
//      into token budgeting. A regression that stripped it would
//      silently push every image to "auto" — billing surprise +
//      worse OCR.
//
//   3. Mixed remote URL + base64 in one message. Same caller, same
//      request — one image hosted, one inlined. The remote URL
//      must reach the upstream verbatim (still as `http(s)://...`,
//      not pre-fetched and inlined as `data:...`); the inlined
//      base64 must reach upstream byte-intact.
//
//      Note: this test only verifies the upstream-side request
//      shape. It does not (and the harness cannot) observe an
//      out-of-band fetch the gateway might issue against the
//      remote URL host — a regression that pre-fetched purely
//      for caching/telemetry, without modifying the upstream
//      payload, would slip through. Treat as a wire-shape pin,
//      not a full SSRF guard. A full SSRF assertion needs a
//      sentinel host that 404s loudly when hit and is observed
//      via egress-network instrumentation; tracked as a
//      follow-up.
//
// Reference:
//   - OpenAI vision API
//     <https://platform.openai.com/docs/guides/vision>
//   - OpenAI Node SDK
//     `ChatCompletionContentPart` / `ChatCompletionContentPartImage`

const CALLER_PLAINTEXT = "sk-vision-edges-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

// Two distinct 1×1 PNG payloads so test (1) catches a regression
// that deduped on hash. Image A is solid red; Image B is solid blue.
// Bytes hand-written, not generated, so a substring match in either
// direction can't accidentally pass.
const PNG_RED_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAACklEQVR42mNkAAIAAAoAAv/lxKUAAAAASUVORK5CYII=";
const PNG_BLUE_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAACklEQVR4AWNg+A8AAQQBAGFm3WgAAAAASUVORK5CYII=";
const DATA_URL_RED = `data:image/png;base64,${PNG_RED_BASE64}`;
const DATA_URL_BLUE = `data:image/png;base64,${PNG_BLUE_BASE64}`;
const REMOTE_URL =
  "https://example.com/fixture/vision-test-image.png";

const NON_STREAM_BODY = {
  id: "chatcmpl-vision-edges-1",
  object: "chat.completion",
  created: Math.floor(Date.now() / 1000),
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: {
        role: "assistant",
        content: "vision edges ok",
      },
      finish_reason: "stop",
    },
  ],
  usage: {
    prompt_tokens: 4,
    completion_tokens: 4,
    total_tokens: 8,
  },
};

describe("vision messages edges e2e: multi-image, detail param, mixed-source", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;
