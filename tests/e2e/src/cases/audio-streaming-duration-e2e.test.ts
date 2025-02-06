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

// The audio length a streamed transcription is priced on.
//
// Two ways it went missing on `stream=true`:
//
// - The upstream reports the length itself — a duration-billed model puts
//   `usage: {type: "duration", seconds: N}` on its terminal
//   `transcript.text.done` event — and the gateway ignored it, pricing the
//   request on the uploaded file instead. What the upstream reports wins,
//   as it already did for a non-streamed transcription.
// - The upload is a WAV written by a streaming encoder, whose RIFF and
//   `data` sizes are the `0xFFFFFFFF` placeholder. That is exactly what
//   OpenAI's own `/v1/audio/speech` returns for `response_format=wav`, and
//   the gateway measured it as no audio at all.
//
// Observed through the per-env OTLP/HTTP fan-out, like the other audio
// usage specs.

const CALLER_PLAINTEXT = "sk-audio-stream-duration";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const REPORTED_SECONDS = 11;
const UPLOADED_SECONDS = 3;

/**
 * `seconds` of 24 kHz 16-bit mono PCM in a RIFF/WAVE container whose sizes
 * are written as a streaming encoder writes them: `sized=false` puts the
 * `0xFFFFFFFF` placeholder in both the RIFF and the `data` size.
 */
function wavBytes(seconds: number, sized: boolean): Uint8Array {
  const sampleRate = 24_000;
  const dataLen = sampleRate * 2 * seconds;
  const buf = Buffer.alloc(44 + dataLen);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(sized ? 36 + dataLen : 0xffffffff, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(sized ? dataLen : 0xffffffff, 40);
  return new Uint8Array(buf);
}

/**
 * A FLAC header declaring 2^36-1 samples at 1 Hz — about 2,000 years of
 * audio, far beyond what the control plane's duration column can hold.
 */
function absurdFlacBytes(): Uint8Array {
  return new Uint8Array([
    ...Buffer.from("fLaC"),
    0x80, 0, 0, 34, // last metadata block: STREAMINFO
    0x10, 0x00, 0x10, 0x00, // block size 4096..4096
    0, 0, 0, 0, 0, 0, // frame sizes unknown
    0x00, 0x00, 0x10, 0xff, 0xff, 0xff, 0xff, 0xff, // 1 Hz, mono, 16-bit, 2^36-1 samples
    ...new Array(16).fill(0), // MD5
    0xff, 0xf8, 0x69, 0x08, 0, 0, 0, 0,
  ]);
}

// OpenAI frames this stream with CRLF.
const FRAME_END = "\r\n\r\n";
function transcriptSse(usage: Record<string, unknown>): string {
  return [
    `data: ${JSON.stringify({ type: "transcript.text.delta", delta: "hello" })}`,
    `data: ${JSON.stringify({ type: "transcript.text.done", text: "hello", usage })}`,
  ]
    .join(FRAME_END)
    .concat(FRAME_END);
}

interface OtlpReceiver {
  url: string;
  spanAttrs: Array<Record<string, string>>;
  /** Exports that did not parse — answered 400 and surfaced by `waitSpan`. */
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
              const attrs: Record<string, string> = {};
