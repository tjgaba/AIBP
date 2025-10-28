import { createHash } from "node:crypto";
import { createServer, type Server, type Socket } from "node:net";
import { WebSocket } from "undici";
import {
  WebSocket as WsClient,
  WebSocketServer,
  type WebSocket as WsSocket,
} from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  agentClaims,
  EtcdClient,
  metricDelta,
  scrapeMetrics,
  SeedClient,
  spawnApp,
  startMockIdp,
  waitConfigPropagation,
  waitForLogLine,
  type MockIdp,
  type SpawnedApp,
} from "../harness/index.js";
import { startMockOtlp, type MockOtlp } from "../harness/otlp-mock.js";

// E2E: /v1/realtime WebSocket relay (#721, AIBP-Cloud#873 §⑤) against a
// real `aibp` binary. Verifies with a live WS handshake what unit tests
// can't fully pin:
//
//   1. Browser-flow auth: the caller key rides the
//      `openai-insecure-api-key.<key>` subprotocol item (Node's native
//      WebSocket client can't set headers — exactly like a browser), and
//      the gateway echoes the `realtime` subprotocol.
//   2. Bidirectional frame relay: a client event reaches the mock
//      upstream verbatim; the upstream's `response.done` reaches the
//      client verbatim.
//   3. The upstream handshake carries the PROVIDER credential and the
//      UPSTREAM model id (`?model=gpt-realtime-mock`), not the caller's
//      key or the gateway alias.
//   4. Auth failure rejects the HTTP upgrade (native client fires
//      an error/close, never `open`).
//   5. The `openai-beta: realtime=v1` opt-in is CLIENT-driven: forwarded
//      upstream only when the caller asked for it. Sending it
//      unconditionally made OpenAI's GA endpoint kill the session with
//      `beta_api_shape_disabled`.
//   6. The upstream dial is bounded by `upstream.connect_timeout_ms`,
//      and the failure it produces is COUNTED. Only this layer can show
//      either: the setting travels from the config file through the real
//      binary into the one outbound stack that is not reqwest, and the
//      counters are read off the real scrape.

const CALLER_PLAINTEXT = "sk-realtime-e2e-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/**
 * `upstream.connect_timeout_ms` for this file's gateway. Well under the
 * shipped 5s default so the black-hole case below stays quick, and far
 * above anything a loopback dial needs, so no other case notices it.
 */
const CONNECT_TIMEOUT_MS = 1_500;

interface RealtimeUpstream {
  port: number;
  handshakes: {
    url: string;
    authorization: string;
    openaiBeta?: string;
    /** Every header of the upstream handshake, for the forwarding case. */
    headers: Record<string, string>;
  }[];
  frames: string[];
  close(): Promise<void>;
}

/** Mock OpenAI Realtime upstream: records the handshake, then answers the
 * first client event with a usage-bearing `response.done` frame. */
async function startRealtimeUpstream(): Promise<RealtimeUpstream> {
  const handshakes: RealtimeUpstream["handshakes"] = [];
  const frames: string[] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket, req) => {
    handshakes.push({
      url: req.url ?? "",
      authorization: (req.headers.authorization as string) ?? "",
      openaiBeta: req.headers["openai-beta"] as string | undefined,
      headers: Object.fromEntries(
        Object.entries(req.headers).map(([k, v]) => [
          k.toLowerCase(),
          Array.isArray(v) ? v.join(",") : String(v ?? ""),
        ]),
      ),
    });
    socket.on("message", (data) => {
      frames.push(data.toString());
      socket.send(
        JSON.stringify({
          type: "response.done",
          response: {
            usage: {
              input_tokens: 9,
              output_tokens: 4,
              input_token_details: { cached_tokens: 0 },
            },
          },
        }),
      );
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    handshakes,
    frames,
    close: () =>
      new Promise<void>((resolve, reject) =>
        wss.close((e) => (e ? reject(e) : resolve())),
      ),
  };
}

/**
 * An upstream that accepts the session and then drops the connection
 * without a close frame on the first client event — a session the upstream
 * cut off mid-flight.
 */
async function startDroppingUpstream(): Promise<{
  port: number;
  /** Client events the upstream received before dropping the session. */
  received: string[];
  close(): Promise<void>;
}> {
  const received: string[] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.on("message", (data) => {
      received.push(data.toString());
      socket.terminate();
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
    port: addr.port,
    received,
    close: () =>
      new Promise<void>((resolve, reject) =>
        wss.close((e) => (e ? reject(e) : resolve())),
      ),
  };
