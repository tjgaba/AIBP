import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync } from "node:fs";
import { createServer, request as httpRequest, type Server } from "node:http";
import { createServer as createHttpsServer } from "node:https";
import { connect as netConnect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  waitForLogLine,
  type SpawnedApp,
} from "../harness/index.js";

// Image, audio and file content parts on the providers whose bridge builds
// its own request shape. Each part reaches the upstream in that upstream's
// own media shape, or the request is refused with a 400 that names the
// part — it is never dropped, which would have the model answer a vision
// request without the image while the caller sees a 200. A URL goes up as a
// reference where the upstream reads that URL itself; otherwise the gateway
// downloads it and sends the bytes inline. The download reaches only
// publicly routable addresses unless the host is in
// `outbound.ssrf_protection.allowed_hosts` or that protection is off: the
// media server below listens on loopback, so `localhost:<port>` is
// allow-listed and `127.0.0.1:<port>`, the same server, is not. Like any
// other upstream request, the download goes through an environment proxy
// and follows `upstream.tls`.
//
// Reference:
//   - <https://platform.openai.com/docs/api-reference/chat/create>
//   - <https://cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/Content>
//   - <https://docs.anthropic.com/en/docs/build-with-claude/vision>
//   - <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ContentBlock.html>

const CALLER_PLAINTEXT = "sk-chat-media-parts-native";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const PNG_B64 = "iVBORw0KGgo=";
const PDF_B64 = "JVBERi0xLjQ=";
const WAV_B64 = "UklGRiQAAABXQVZF";

const ANTHROPIC_REPLY = {
  id: "msg_media",
  type: "message",
  role: "assistant",
  model: "claude",
  content: [{ type: "text", text: "ok" }],
  stop_reason: "end_turn",
  usage: { input_tokens: 7, output_tokens: 1 },
};
const GEMINI_REPLY = {
  candidates: [
    { content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" },
  ],
  usageMetadata: { promptTokenCount: 7, candidatesTokenCount: 1, totalTokenCount: 8 },
};
const CONVERSE_REPLY = {
  output: { message: { role: "assistant", content: [{ text: "ok" }] } },
  stopReason: "end_turn",
  usage: { inputTokens: 7, outputTokens: 1, totalTokens: 8 },
  metrics: { latencyMs: 1 },
};

const PNG = Buffer.from(PNG_B64, "base64");
const PDF = Buffer.from(PDF_B64, "base64");
const MAX_BYTES = 1024;
const PAD_BYTES = 1500;

interface MediaServer {
  port: number;
  hits: Map<string, number>;
  close(): Promise<void>;
}

/** Serves media over plain http on every loopback address. */
async function startMediaServer(): Promise<MediaServer> {
  const hits = new Map<string, number>();
  let port = 0;
  const server: Server = createServer((req, res) => {
    const path = (req.url ?? "/").split("?")[0];
    hits.set(path, (hits.get(path) ?? 0) + 1);
    const send = (status: number, type: string, body: Buffer | string) => {
      res.statusCode = status;
      res.setHeader("content-type", type);
      res.end(body);
    };
    switch (path) {
      case "/cat.png":
        return send(200, "image/png", PNG);
      case "/untyped":
        return send(200, "application/octet-stream", PNG);
      case "/doc.pdf":
        return send(200, "application/pdf", PDF);
      case "/pad-a.png":
      case "/pad-b.png":
        return send(200, "image/png", Buffer.concat([PNG, Buffer.alloc(PAD_BYTES - PNG.length, 7)]));
      case "/big.png":
        return send(200, "image/png", Buffer.alloc(MAX_BYTES * 2, 1));
      case "/to-private.png":
        res.statusCode = 302;
        res.setHeader("location", `http://127.0.0.1:${port}/cat.png`);
        return res.end();
      case "/to-allowed.png":
        res.statusCode = 302;
        res.setHeader("location", `http://localhost:${port}/cat.png`);
        return res.end();
      case "/to-gone.png":
        res.statusCode = 302;
        res.setHeader("location", `http://localhost:${port}/gone.png`);
        return res.end();
      default:
        return send(404, "text/plain", "not found");
    }
  });
  await new Promise<void>((resolve) => server.listen(0, resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  port = addr.port;
  return {
    port,
    hits,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((e) => (e ? reject(e) : resolve())),
      ),
  };
}

interface RecordingUpstream {
  baseUrl: string;
  received: Array<{ path: string; body: string }>;
  close(): Promise<void>;
}

/** One upstream for every adapter, answering in the shape the path asks
 * for. */
async function startUpstream(): Promise<RecordingUpstream> {
  const received: Array<{ path: string; body: string }> = [];
  const server: Server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "/").split("?")[0];
      received.push({ path, body: Buffer.concat(chunks).toString("utf8") });
      const reply = path.endsWith(":generateContent")
        ? GEMINI_REPLY
        : path.endsWith("/converse")
          ? CONVERSE_REPLY
          : ANTHROPIC_REPLY;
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

const text = (t: string) => ({ type: "text", text: t });
const image = (url: string, extra: Record<string, unknown> = {}) => ({
  type: "image_url",
  image_url: { url, ...extra },
});
const audio = { type: "input_audio", input_audio: { data: WAV_B64, format: "wav" } };
const pdf = {
  type: "file",
  file: { file_data: `data:application/pdf;base64,${PDF_B64}`, filename: "a.pdf" },
};

describe("chat media content parts → native provider media shapes", () => {
  let app: SpawnedApp | undefined;
  let upstream: RecordingUpstream | undefined;
  let media: MediaServer | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startUpstream();
    media = await startMediaServer();
    app = await spawnApp({
      extra: {
        upstream: { media_fetch: { max_bytes: MAX_BYTES } },
        outbound: { ssrf_protection: { allowed_hosts: [`localhost:${media.port}`] } },
      },
    });
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const anthropicPk = await seed.createProviderKey({
      display_name: "media-anthropic-pk",
      provider: "anthropic",
      adapter: "anthropic",
      secret: "sk-ant-mock",
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "media-claude",
      provider: "anthropic",
      model_name: "claude-3-5-haiku-20241022",
      provider_key_id: anthropicPk.id,
    });

    const vertexPk = await seed.createProviderKey({
      display_name: "media-vertex-pk",
      provider: "google",
      adapter: "vertex",
      secret: JSON.stringify({
        access_token: "ya29.media-e2e",
        project: "proj-e2e",
        region: "us-central1",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "media-gemini",
      provider: "google",
      model_name: "gemini-2.5-flash",
      provider_key_id: vertexPk.id,
    });
    await seed.createModel({
      display_name: "media-vertex-claude",
      provider: "google",
      model_name: "claude-3-5-haiku@20241022",
      provider_key_id: vertexPk.id,
    });

    const bedrockPk = await seed.createProviderKey({
      display_name: "media-bedrock-pk",
      provider: "bedrock",
      adapter: "bedrock",
      secret: JSON.stringify({
        access_key_id: "AKIA-media-e2e",
        secret_access_key: "sk-media-e2e",
        region: "us-west-2",
      }),
      api_base: upstream.baseUrl,
    });
    await seed.createModel({
      display_name: "media-nova",
      provider: "bedrock",
      model_name: "amazon.nova-pro-v1:0",
      provider_key_id: bedrockPk.id,
    });
    await seed.createModel({
      display_name: "media-bedrock-claude",
      provider: "bedrock",
      model_name: "anthropic.claude-3-5-haiku-20241022-v1:0",
      provider_key_id: bedrockPk.id,
    });

    // Seeded last, so this key authenticating implies the whole seed set
    // has reached the gateway's snapshot.
    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [
        "media-claude",
        "media-gemini",
        "media-vertex-claude",
        "media-nova",
        "media-bedrock-claude",
      ],
    });
    await waitConfigPropagation(async () => {
      const res = await fetch(`${app!.proxyUrl}/v1/models`, {
        headers: { authorization: `Bearer ${CALLER_PLAINTEXT}` },
      });
      await res.text();
      return res.status === 200;
    });
  });

  afterAll(async () => {
    await app?.exit();
    await upstream?.close();
    await media?.close();
  });

  /** A URL on the media server through the allow-listed name. */
  const allowed = (path: string) => `http://localhost:${media!.port}${path}`;
  /** The same server through an address that is not allow-listed. */
  const unlisted = (path: string) => `http://127.0.0.1:${media!.port}${path}`;
  const hits = (path: string) => media!.hits.get(path) ?? 0;

  async function post(path: string, body: unknown): Promise<{ status: number; text: string }> {
    const res = await fetch(`${app!.proxyUrl}${path}`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${CALLER_PLAINTEXT}`,
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
    });
    return { status: res.status, text: await res.text() };
  }

  /** Sends one user turn through `path` and returns the body the
   * upstream received. */
  async function forwarded(path: string, body: unknown): Promise<Record<string, any>> {
    const before = upstream!.received.length;
    const res = await post(path, body);
    expect(res.status, res.text).toBe(200);
    expect(upstream!.received.length - before).toBe(1);
    return JSON.parse(upstream!.received.at(-1)!.body);
  }

  const chat = (model: string, content: unknown[]) =>
    forwarded("/v1/chat/completions", { model, messages: [{ role: "user", content }] });

  /** Sends a request that must be refused before it reaches the upstream,
   * and returns the error message. */
  async function refused(model: string, messages: unknown[], stream = false): Promise<string> {
    const before = upstream!.received.length;
    const res = await post("/v1/chat/completions", { model, messages, stream });
    expect(res.status, res.text).toBe(400);
    expect(upstream!.received.length - before).toBe(0);
    return JSON.parse(res.text).error.message as string;
  }

  const ready = (ctx: { skip: () => void }) => {
    if (!etcdReachable || !app || !upstream || !media) {
      ctx.skip();
      return false;
    }
    return true;
  };

  test("gemini: inline data and gs:// / https references become inlineData and fileData", async (ctx) => {
    if (!ready(ctx)) return;
    const body = await chat("media-gemini", [
      text("What color?"),
      image(`data:image/png;base64,${PNG_B64}`),
      image("gs://bucket/cat.jpg"),
      image("https://img.example/cat", { format: "image/webp" }),
      audio,
      pdf,
    ]);
    expect(body.contents).toEqual([
      {
        role: "user",
        parts: [
          { text: "What color?" },
          { inlineData: { mimeType: "image/png", data: PNG_B64 } },
          { fileData: { mimeType: "image/jpeg", fileUri: "gs://bucket/cat.jpg" } },
          { fileData: { mimeType: "image/webp", fileUri: "https://img.example/cat" } },
          { inlineData: { mimeType: "audio/wav", data: WAV_B64 } },
          { inlineData: { mimeType: "application/pdf", data: PDF_B64 } },
        ],
      },
    ]);
  });

  test("gemini: an image reaches it through /v1/messages and /v1/responses too", async (ctx) => {
    if (!ready(ctx)) return;
    const viaMessages = await forwarded("/v1/messages", {
      model: "media-gemini",
      max_tokens: 16,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "What color?" },
            { type: "image", source: { type: "base64", media_type: "image/png", data: PNG_B64 } },
          ],
        },
      ],
    });
    const viaResponses = await forwarded("/v1/responses", {
      model: "media-gemini",
      input: [
        {
