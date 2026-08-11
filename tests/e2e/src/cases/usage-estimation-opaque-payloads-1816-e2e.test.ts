import { createHash, randomBytes } from "node:crypto";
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
import { startMockSls, waitForSlsLog, type MockSls } from "../harness/sls-mock.js";

// E2E for AIBP-Cloud#1816: when the upstream reports no usage, the
// gateway's local prompt estimate must not tokenize images or opaque
// payloads as text. A coding agent's request routinely carries a
// screenshot inside a tool output and an encrypted reasoning item; counted
// as text, a few hundred KiB of base64 becomes hundreds of thousands of
// "prompt tokens" in the usage record, the cost and the rate-limit
// counters.
//
// What the request really costs: a handful of short text fields plus one
// image. An image is at most a couple of thousand tokens under OpenAI's
// vision token formula (85 + 170 per 512-px tile of the fitted image), so
// the whole prompt stays far below the bound asserted here, while the
// base64 alone — ~700 KiB — would be well over 100k tokens as text.
const PROMPT_TOKEN_CEILING = 5_000;

const CALLER_PLAINTEXT = "sk-usage-estimation-1816-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "est-1816-events";

/** A PNG of the given size: a valid signature + IHDR, then incompressible
 * filler standing in for the pixel data. */
function pngBase64(width: number, height: number, fillerBytes: number): string {
  const header = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(header, 0);
  header.writeUInt32BE(13, 8);
  header.write("IHDR", 12, "ascii");
  header.writeUInt32BE(width, 16);
  header.writeUInt32BE(height, 20);
  header.set([8, 6, 0, 0, 0], 24);
  return Buffer.concat([header, randomBytes(fillerBytes)]).toString("base64");
}

const IMAGE_BASE64 = pngBase64(1024, 2048, 384 * 1024);
const ENCRYPTED_REASONING = randomBytes(256 * 1024).toString("base64");

// Streams that end without any usage (a relay that drops it, or a client
// that went away before the terminal event).
const RESPONSES_STREAM_NO_USAGE = [
  '{"type":"response.created","response":{"id":"resp_1816"}}',
  '{"type":"response.output_text.delta","delta":"Done"}',
  "[DONE]",
];
const MESSAGES_STREAM_NO_USAGE = [
  JSON.stringify({
    type: "message_start",
    message: { id: "msg_1816", role: "assistant", content: [], model: "relay-claude", stop_reason: null },
  }),
  JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }),
  JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Done" } }),
  JSON.stringify({ type: "content_block_stop", index: 0 }),
  JSON.stringify({ type: "message_stop" }),
];

describe("usage estimation (AIBP-Cloud#1816): images and opaque payloads are not counted as text", () => {
  let app: SpawnedApp | undefined;
  let sls: MockSls | undefined;
  let responsesUpstream: OpenAiUpstream | undefined;
  let messagesUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    responsesUpstream = await startOpenAiUpstream({ streamEvents: RESPONSES_STREAM_NO_USAGE });
