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

// E2E for AIBP-Cloud#1138 / api7/aibp#457: a transcription billed by
// audio length must carry that length off the gateway.
//
// whisper-class models report `usage: {type: "duration", seconds: N}` and
// no token counts at all, so a token-only usage event leaves cp-api with
// nothing to price the request with. And because `response_format=text`
// answers with a body that carries no usage whatsoever, the cost basis
// cannot come from the response alone — otherwise the caller decides
// whether the request is metered by choosing a response format.
//
// Usage telemetry has no cp-api receiver in DP e2e, so the emitted value
// is observed through the per-env OTLP/HTTP fan-out.

const CALLER_PLAINTEXT = "sk-issue-1138-duration";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const REPORTED_SECONDS = 11;
const UPLOADED_SECONDS = 3;

/** `seconds` of 8 kHz 16-bit mono PCM in a minimal RIFF/WAVE container. */
function wavBytes(seconds: number): Uint8Array {
  const sampleRate = 8000;
  const dataLen = sampleRate * 2 * seconds;
  const buf = Buffer.alloc(44 + dataLen);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataLen, 4);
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
  buf.writeUInt32LE(dataLen, 40);
  return new Uint8Array(buf);
}

interface OtlpReceiver {
  url: string;
  spanAttrs: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spanAttrs: Array<Record<string, string>> = [];
  const server: Server = createServer((req, res) => {
