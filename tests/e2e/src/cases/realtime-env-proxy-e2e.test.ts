import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { createServer as createHttpsServer } from "node:https";
import { connect as netConnect, createServer as createNetServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { WebSocket as WsClient, WebSocketServer } from "ws";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the Realtime upstream WebSocket honours the proxy environment the
// same way every other upstream call does. A `wss://` upstream is reached
// through an HTTP CONNECT tunnel to `HTTPS_PROXY`, with the proxy URL's
// credentials as `Proxy-Authorization` and the upstream TLS (under
// `upstream.tls`) run inside the tunnel; a host `NO_PROXY` covers is
// dialled directly.
//
// The proxied upstream's host name resolves nowhere: only the proxy knows
// where it lives, so a gateway that dials it directly fails the session.

const CALLER = "sk-realtime-env-proxy";
const PROXIED_HOST = "realtime-upstream.invalid";
const PROXY_USER = "rt-user";
const PROXY_PASS = "rt-pass";

interface Upstream {
  port: number;
  handshakes: string[];
  close(): Promise<void>;
}

/** Answers the first client event with a `response.done` frame and
 * records each handshake's request URL. */
function serveRealtime(wss: WebSocketServer, handshakes: string[]): void {
  wss.on("connection", (socket, req) => {
    handshakes.push(req.url ?? "");
    socket.on("message", () =>
      socket.send(
        JSON.stringify({
          type: "response.done",
          response: { usage: { input_tokens: 3, output_tokens: 2 } },
        }),
      ),
    );
  });
}

function listening(server: Server): Promise<number> {
  return new Promise((resolve) =>
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      if (addr === null || typeof addr === "string") throw new Error("no port");
      resolve(addr.port);
    }),
  );
}

function closing(server: Server, wss: WebSocketServer): Promise<void> {
  for (const c of wss.clients) c.terminate();
  return new Promise((resolve) => {
    wss.close();
    server.closeAllConnections();
    server.close(() => resolve());
  });
}

interface KeyPair {
  key: Buffer;
  cert: Buffer;
}

/** A self-signed certificate for `PROXIED_HOST` and `localhost`, or
 * `undefined` without openssl. */
function selfSigned(): KeyPair | undefined {
  try {
    execFileSync("openssl", ["version"], { stdio: "ignore" });
  } catch {
    return undefined;
  }
  const dir = mkdtempSync(join(tmpdir(), "aibp-rt-proxy-tls-"));
  execFileSync(
    "openssl",
    [
      "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
      "-keyout", join(dir, "key.pem"), "-out", join(dir, "cert.pem"),
      "-subj", `/CN=${PROXIED_HOST}`,
      "-addext", `subjectAltName=DNS:${PROXIED_HOST},DNS:localhost`,
    ],
    { stdio: "ignore" },
  );
  return { key: readFileSync(join(dir, "key.pem")), cert: readFileSync(join(dir, "cert.pem")) };
}

/** A `wss://` Realtime upstream. */
async function startTlsUpstream(tls: KeyPair): Promise<Upstream> {
  const server = createHttpsServer(tls);
  const wss = new WebSocketServer({ server });
