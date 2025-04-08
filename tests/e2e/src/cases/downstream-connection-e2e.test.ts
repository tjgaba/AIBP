import { createHash } from "node:crypto";
import { connect, type Socket } from "node:net";
import { Agent, fetch as fetchWithDispatcher } from "undici";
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

// E2E for AIBP-Cloud#1126: the inbound half of the connection layer.
//
//   - `downstream.idle_timeout_secs` closes a client connection that sits
//     idle *between* requests. The whole point of putting it on hyper's
//     header-read timer is that it must never touch a request in flight,
//     however long the model takes, so both halves are asserted here.
//   - `downstream.sse_keepalive_interval_secs` keeps bytes moving on a
//     streaming response while the model produces nothing, so a proxy in
//     front doesn't call the connection abandoned. Asserted on all three
//     SSE shapes, which reach the client through three different code
//     paths: axum's `Sse` keep-alive (chat), the bridged Anthropic
//     encoder (messages), and the raw byte passthrough (responses).

const CALLER_PLAINTEXT = "sk-downstream-conn-1126";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const IDLE_TIMEOUT_S = 2;
// Client-side pool hygiene for the idle-timeout suite ONLY: with a 2s
// server idle deadline, a keep-alive socket left in the default global
// fetch pool by an earlier probe can be FIN'd by the gateway at the very
// moment a later test reuses it — the exact stale-connection race the
// feature documentation warns about, surfacing here as a flaky
// "SocketError: other side closed". Discarding idle sockets client-side
// well before the server deadline (0.5s < 2s) makes reuse always safe,
// so the assertions stay about the gateway, not the client pool.
const idleSuiteAgent = new Agent({
  keepAliveTimeout: 500,
  keepAliveMaxTimeout: 500,
});
const idleSuiteFetch: typeof fetchWithDispatcher = (url, init) =>
  fetchWithDispatcher(url, { ...init, dispatcher: idleSuiteAgent });
// Comfortably longer than the idle timeout: a request in flight for this
// long must survive, which is exactly what the naive "close anything quiet"
// implementation would get wrong.
const UPSTREAM_THINK_MS = IDLE_TIMEOUT_S * 1000 + 1500;

const HEARTBEAT_INTERVAL_S = 1;
const FIRST_EVENT_DELAY_MS = 2500;

function chatChunk(content: string): string {
  return JSON.stringify({
    id: "evt",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: { content }, finish_reason: null }],
  });
}

function chatFinish(): string {
  return JSON.stringify({
    id: "evt",
    object: "chat.completion.chunk",
    model: "gpt-4o-mini",
    choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  });
}

const RESPONSES_EVENTS = [
  JSON.stringify({ type: "response.created", response: { id: "resp_1126" } }),
  JSON.stringify({ type: "response.output_text.delta", delta: "late" }),
  JSON.stringify({
    type: "response.completed",
    response: {
      id: "resp_1126",
      status: "completed",
      usage: { input_tokens: 1, output_tokens: 1 },
    },
  }),
  "[DONE]",
];

/**
 * Send one keep-alive request on a raw socket, then report how long the
 * server left the connection open afterwards. Resolves `null` if the
 * connection was still open when `waitMs` elapsed.
 */
function idleUntilClose(port: number, waitMs: number): Promise<number | null> {
  return new Promise((resolve, reject) => {
    const socket: Socket = connect(port, "127.0.0.1");
    let responded = false;
    let idleStartedAt = 0;
    const timer = setTimeout(() => {
      socket.destroy();
      resolve(null);
    }, waitMs);

    socket.on("connect", () => {
      socket.write("GET /livez HTTP/1.1\r\nHost: e2e\r\nConnection: keep-alive\r\n\r\n");
    });
    socket.on("data", (buf) => {
      if (responded) return;
      responded = true;
      expect(buf.toString("utf8")).toContain("HTTP/1.1 200");
      idleStartedAt = Date.now();
    });
    socket.on("close", () => {
      clearTimeout(timer);
      if (!responded) {
        reject(new Error("connection closed before the response arrived"));
        return;
      }
      resolve(Date.now() - idleStartedAt);
    });
    socket.on("error", (err) => {
      clearTimeout(timer);
      reject(err);
    });
  });
}

/** Read a streaming response body to completion as text. */
async function readStream(res: Response): Promise<string> {
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let text = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    text += decoder.decode(value, { stream: true });
  }
  return text;
