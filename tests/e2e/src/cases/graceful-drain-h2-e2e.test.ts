import { createHash } from "node:crypto";
import http2 from "node:http2";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the retirement signal an HTTP/2 downstream gets during a drain.
//
// `graceful-drain-e2e` covers the HTTP/1.1 half, where retirement is a
// response header: a client that pools connections sees `Connection:
// close` on whatever it is served during the window and retires the
// connection as it uses it. HTTP/2 forbids that header (RFC 9113 §8.2.2)
// and has no header in its place — its retirement signal is GOAWAY, a
// connection-level frame.
//
// So the gateway sends one when the drain STARTS, and that is the whole
// of what this spec pins:
//
//   - the frame arrives at SIGTERM, not when the listener finally closes
//     — otherwise an h2 downstream keeps dispatching onto the connection
//     for the entire grace period and the drain never converges;
//   - GOAWAY does not cut off the streams already running on it;
//   - and it does not take the listener with it, because a balancer is
//     still routing new connections here until its next health check.
//
// Node's `http2.connect()` over `http://` speaks h2c with prior
// knowledge, which is how a fronting proxy configured for HTTP/2
// upstreams reaches the gateway — no TLS, no ALPN.

const CALLER_PLAINTEXT = "sk-drain-h2-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");

const DRAIN_WINDOW_SECS = 5;
/** Longer than the drain window, so it is still running when GOAWAY lands. */
const SLOW_UPSTREAM_MS = 9_000;

interface H2Response {
  status: number;
  body: string;
}

function chatOverH2(session: http2.ClientHttp2Session): Promise<H2Response> {
  return new Promise((resolve, reject) => {
    const stream = session.request({
      ":method": "POST",
      ":path": "/v1/chat/completions",
      authorization: `Bearer ${CALLER_PLAINTEXT}`,
      "content-type": "application/json",
    });
    let status = 0;
    const chunks: Buffer[] = [];
    stream.on("response", (headers) => {
      status = Number(headers[":status"] ?? 0);
    });
    stream.on("data", (chunk: Buffer) => chunks.push(chunk));
    stream.on("end", () => resolve({ status, body: Buffer.concat(chunks).toString() }));
    stream.on("error", reject);
    stream.end(
      JSON.stringify({ model: "drain-h2", messages: [{ role: "user", content: "hi" }] }),
    );
  });
}

function getOverH2(session: http2.ClientHttp2Session, path: string): Promise<H2Response> {
  return new Promise((resolve, reject) => {
    const stream = session.request({ ":method": "GET", ":path": path });
    let status = 0;
    const chunks: Buffer[] = [];
    stream.on("response", (headers) => {
      status = Number(headers[":status"] ?? 0);
    });
    stream.on("data", (chunk: Buffer) => chunks.push(chunk));
    stream.on("end", () => resolve({ status, body: Buffer.concat(chunks).toString() }));
    stream.on("error", reject);
    stream.end();
  });
}

/** Resolves with the GOAWAY's last-stream-id, or rejects on timeout. */
function goaway(session: http2.ClientHttp2Session, timeoutMs: number): Promise<number> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(
      () => reject(new Error(`no GOAWAY within ${timeoutMs}ms`)),
      timeoutMs,
