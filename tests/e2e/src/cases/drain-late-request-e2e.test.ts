import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { connect, type AddressInfo, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { connect as tlsConnect } from "node:tls";
import { afterEach, describe, expect, test } from "vitest";
import { spawnApp, waitForLogLine, type SpawnedApp } from "../harness/index.js";

// E2E: a connection accepted during the drain whose request only arrives
// after the drain has ended.
//
// The drain ends the first moment nothing is in flight, and a connection
// that has been accepted but has not sent its request yet carries nothing
// in flight: a client's pre-connected pool entry, or a request still in
// transit when the balancer routed it here. The gateway does not cut a
// connection during a drain, so that request must still be served and
// answered — with `Connection: close`, like every response during the
// drain — rather than the connection closing with no response at all.
// That holds on a TLS listener too, where the handshake has completed
// but not a byte of the request has been read when the drain ends.

const CALLER_PLAINTEXT = "sk-drain-late-request";
const CALLER_KEY_ENV = "DRAIN_LATE_REQUEST_CALLER_KEY";
const MODEL = "drain-late-request";

/** Enough connections that a per-connection coin flip cannot pass by luck. */
const LATE_CONNECTIONS = 8;

interface Mock {
  server: Server;
  port: number;
  /** Marker → how many times the upstream received it. */
  received: Map<string, number>;
}

async function startMock(): Promise<Mock> {
  const received = new Map<string, number>();
  const server = createServer(async (req: IncomingMessage, res) => {
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(c as Buffer);
    const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    const marker: string = body.messages?.[0]?.content ?? "";
    received.set(marker, (received.get(marker) ?? 0) + 1);
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        id: `cmpl-${marker}`,
        object: "chat.completion",
        created: 1,
        model: "gpt-4o-mini",
        choices: [
          { index: 0, message: { role: "assistant", content: marker }, finish_reason: "stop" },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );
