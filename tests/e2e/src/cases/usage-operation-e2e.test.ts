import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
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

// AIBP-Cloud#1461: a customer auditing traffic in SLS asked how to tell a
// text request from an image or a video one. Nothing on the event answered
// it — every OpenAI-shaped route reports `inbound_protocol=openai`, and the
// only remaining discriminator was a regex over a captured prompt, which the
// exporter this suite configures (`content_mode = metadata_only`) does not
// have and which a video submission (zero tokens, no captured content) would
// not answer anyway.
//
// So the whole suite runs against a metadata_only exporter deliberately: that
// is the customer's configuration, and it is the one where the field has to
// stand on its own.
//
// The assertions that matter are the ones a coarser label cannot make:
//   - /v1/chat/completions vs /v1/responses vs /v1/messages — three routes
//     that used to be one undifferentiated `openai` stream;
//   - /v1/images/generations vs /v1/images/edits — one handler, one metric
//     label, two operations;
//   - POST /v1/videos — the zero-token, no-content event the customer could
//     not tell apart from any other zero-token call;
//   - a REFUSED request — the operation says what was asked for, so it is on
//     the row whether or not anything came back.

const CALLER_PLAINTEXT = "sk-usage-operation-1461-PLAINTEXT";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const PROVIDER_SECRET = "sk-mock-usage-operation";

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const META_LOGSTORE = "operation-events";

/** Each request carries its own model alias, which is what joins its SLS row. */
const CHAT_MODEL = "op1461-chat";
const RESPONSES_MODEL = "op1461-responses";
const IMAGES_MODEL = "op1461-images";
const SPEECH_MODEL = "op1461-speech";
/** Serves BOTH audio-upload routes, so their rows differ only by the field under test. */
const AUDIO_IN_MODEL = "op1461-audio-in";
const VIDEO_MODEL = "op1461-video";

function chatBody(text: string) {
  return {
    id: "chatcmpl-op1461",
    object: "chat.completion",
    created: 1_700_000_000,
    model: "mock-model",
    choices: [
      { index: 0, message: { role: "assistant", content: text }, finish_reason: "stop" },
    ],
    usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
  };
}

function responsesBody(text: string) {
  return {
    id: "resp_op1461",
    object: "response",
    status: "completed",
    model: "mock-model",
    output: [
      {
        type: "message",
        id: "msg_op1461",
        role: "assistant",
        content: [{ type: "output_text", text }],
      },
    ],
    usage: { input_tokens: 5, output_tokens: 3, total_tokens: 8 },
  };
}

async function postJson(app: SpawnedApp, path: string, body: unknown): Promise<Response> {
  const res = await fetch(`${app.proxyUrl}${path}`, {
