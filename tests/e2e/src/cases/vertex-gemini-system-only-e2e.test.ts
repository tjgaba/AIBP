import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a chat request holding only a system message, sent to a Gemini model
// on Vertex, is answered.
//
// The system message becomes Gemini's `systemInstruction`, which leaves no
// conversation turn in `contents` — and Gemini rejects an empty `contents`.
// The gateway sends a single blank user turn in its place, so the model
// answers the instructions alone.

const CALLER_PLAINTEXT = "sk-vertex-gemini-system-only";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const MODEL = "vertex-gemini-system-only";
const INSTRUCTIONS = "Reply with the single word: ready.";

const GEMINI_REPLY = {
  candidates: [{ content: { role: "model", parts: [{ text: "ready" }] }, finishReason: "STOP" }],
  usageMetadata: { promptTokenCount: 9, candidatesTokenCount: 1, totalTokenCount: 10 },
  modelVersion: "gemini-2.5-flash",
};

describe("Vertex Gemini: a system-only chat request", () => {
  let app: SpawnedApp | undefined;
  let upstream: Server | undefined;
  const received: Array<{ path: string; body: any }> = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = createServer((req, res) => {
      let raw = "";
