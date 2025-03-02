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

// A Chat Completions `developer` message on the providers whose bridge
// builds its own request shape. None of them has a positional developer
// role, so the instruction goes where each one keeps system instructions:
// Anthropic's top-level `system`, Gemini's `systemInstruction`, Converse's
// `system[]`. It must never be forwarded as a conversation turn.
//
// Reference:
//   - <https://platform.openai.com/docs/api-reference/chat/create>
//   - <https://docs.anthropic.com/en/api/messages>
//   - <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference>
//   - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html>

const CALLER_PLAINTEXT = "sk-chat-developer-role-native";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const INSTRUCTION = "Follow application instructions";

interface RecordingUpstream {
  baseUrl: string;
  received: Array<{ path: string; body: string }>;
  close(): Promise<void>;
}

async function startJsonUpstream(reply: unknown): Promise<RecordingUpstream> {
  const received: Array<{ path: string; body: string }> = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      received.push({
        path: (req.url ?? "/").split("?")[0],
        body: Buffer.concat(chunks).toString("utf8"),
      });
      res.statusCode = 200;
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify(reply));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    received,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((e) => (e ? reject(e) : resolve())),
      ),
  };
}

describe("chat developer role → native provider instruction slots", () => {
  let app: SpawnedApp | undefined;
  let anthropic: RecordingUpstream | undefined;
  let gemini: RecordingUpstream | undefined;
  let bedrock: RecordingUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    anthropic = await startJsonUpstream({
      id: "msg_dev",
      type: "message",
      role: "assistant",
      model: "claude-3-5-haiku-20241022",
      content: [{ type: "text", text: "ok" }],
      stop_reason: "end_turn",
