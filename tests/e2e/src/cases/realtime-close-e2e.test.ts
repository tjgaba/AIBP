import { createHash } from "node:crypto";
import { WebSocket as WsClient, WebSocketServer, type WebSocket as WsSocket } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the /v1/realtime close handshake (RFC 6455 §5.5.1) in both
// directions. A client that closes gets a Close back instead of an
// abnormal 1006; an upstream that closes reaches the client with its
// code and reason, preceded by an `error` event unless the close was
// normal, and with 1011 where the upstream's code may not be sent on.

const CALLER = "sk-realtime-close-e2e";

interface CloseUpstream {
  port: number;
  /** Close codes the upstream received from the gateway. */
  closesSeen: number[];
  close(): Promise<void>;
}

/** Mock Realtime upstream: greets with `session.created`, then obeys
 * `test.close` / `test.close-empty` / `test.close-raw` / `test.drop`
 * control events. */
async function startUpstream(): Promise<CloseUpstream> {
  const closesSeen: number[] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  wss.on("connection", (socket: WsSocket) => {
    socket.send(JSON.stringify({ type: "session.created", session: {} }));
    socket.on("close", (code) => closesSeen.push(code));
    socket.on("message", (data) => {
      const ev = JSON.parse(data.toString()) as { type: string; code?: number; reason?: string };
      if (ev.type === "test.close") socket.close(ev.code, ev.reason);
      // A Close frame with no status code: reads as 1005, which is reserved.
      if (ev.type === "test.close-empty") socket.close();
      if (ev.type === "test.drop") socket.terminate();
      // A Close frame written byte by byte, for what `ws` refuses to send:
      // a code that may not be sent, or a control frame over 125 bytes.
      if (ev.type === "test.close-raw") {
        const payload = Buffer.concat([
          Buffer.from([ev.code! >> 8, ev.code! & 0xff]),
          Buffer.from(ev.reason ?? ""),
        ]);
        const header =
          payload.length < 126
            ? Buffer.from([0x88, payload.length])
            : Buffer.from([0x88, 126, payload.length >> 8, payload.length & 0xff]);
        (socket as unknown as { _socket: NodeJS.WritableStream })._socket.write(
          Buffer.concat([header, payload]),
        );
      }
    });
  });
  await new Promise<void>((resolve) => wss.on("listening", resolve));
  const addr = wss.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return {
