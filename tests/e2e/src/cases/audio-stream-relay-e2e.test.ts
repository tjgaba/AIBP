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

// E2E regression for #998: the audio endpoints must relay a response as
// it arrives, not collect it and hand the caller one write at the end.
//
// The functional assertions on these routes all passed before the fix —
// the caller got the right transcript and the right audio — because a
// buffered relay differs from a streaming one only in DELIVERY SHAPE.
// Both legs below therefore measure time and chunk count, not content:
// the mock upstream trickles its response over ~1s and the spec asserts
// the caller sees that same spread. Pre-fix each leg read exactly one
// chunk with a zero spread.

const CALLER_PLAINTEXT = "sk-issue-998-audio-stream-relay";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** ~1s of upstream deltas: 8 frames, 120ms apart. */
const CHUNK_DELAY_MS = 120;
const TRANSCRIPT_FRAMES = [
  ...["Streaming", " recognition", " emits", " partial", " results"].map(
    (delta) =>
      `data: ${JSON.stringify({ type: "transcript.text.delta", delta })}\n\n`,
  ),
  `data: ${JSON.stringify({
    type: "transcript.text.done",
    text: "Streaming recognition emits partial results",
    usage: {
      type: "tokens",
      input_tokens: 26,
      output_tokens: 12,
      total_tokens: 38,
    },
  })}\n\n`,
  "data: [DONE]\n\n",
];
const SPEECH_CHUNKS = ["ID3", "audio-part-1", "audio-part-2", "audio-part-3"];

/** One measured read loop over a response body. */
interface Delivery {
  chunks: number;
  firstByteMs: number;
  lastByteMs: number;
  body: string;
}

async function measure(res: Response): Promise<Delivery> {
  const started = Date.now();
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  const out: Delivery = {
    chunks: 0,
    firstByteMs: 0,
    lastByteMs: 0,
    body: "",
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (out.chunks === 0) out.firstByteMs = Date.now() - started;
    out.chunks += 1;
    out.lastByteMs = Date.now() - started;
    out.body += decoder.decode(value, { stream: true });
  }
  return out;
}

/** A whole-file speech answer, served with a Content-Length. */
const WHOLE_SPEECH_BODY = "ID3whole-file-audio-body";

describe("the audio endpoints relay their response as it arrives (#998)", () => {
  let app: SpawnedApp | undefined;
  let transcribeUpstream: OpenAiUpstream | undefined;
  let speechUpstream: OpenAiUpstream | undefined;
  let wholeSpeechUpstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // The upload is multipart, so the mock can't be driven off a
    // `stream: true` JSON field — it serves the SSE frames as the raw
    // streaming 200 body instead.
    transcribeUpstream = await startOpenAiUpstream({
      rawStreamFrames: TRANSCRIPT_FRAMES,
      eventDelayMs: CHUNK_DELAY_MS,
    });
    speechUpstream = await startOpenAiUpstream({
      rawBodyChunks: SPEECH_CHUNKS,
      rawContentType: "audio/mpeg",
      eventDelayMs: CHUNK_DELAY_MS,
    });

