import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { connect, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { connect as tlsConnect } from "node:tls";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForLogLine,
  waitForSlsLog,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E (AIBP-Cloud#1915): PROXY protocol v1 / v2 on the proxy listeners.
//
// A layer-4 balancer that rewrites the source address prepends a PROXY
// header naming the real client. The gateway detects it on its own, and
// honours it only from a socket peer inside `proxy.real_ip.trusted_proxies`.
// The e2e client is loopback, so trusting 127.0.0.1 makes it the balancer.
//
// Pinned contract:
//   - trusted peer + v2 / v1 header: the header's source is the client —
//     UsageEvent `client_source_ip`, the request span's `peer`, and what a
//     model's `allowed_cidrs` is checked against;
//   - the same on a TLS listener, header in front of the ClientHello;
//   - a trusted peer that sends no header is served as before;
//   - v2 LOCAL keeps the socket address;
//   - the header's source is the peer `x-forwarded-for` trust is judged
//     on: untrusted → XFF ignored, trusted → XFF walked;
//   - a header from a peer outside the list closes the connection;
//   - on a dual-stack `[::]` listener an IPv4 client is the IPv4 address
//     (not `::ffff:a.b.c.d`), so an IPv4 `trusted_proxies` entry matches
//     it and it is reported as plain IPv4.

const CALLER_PLAINTEXT = "sk-proxy-protocol-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
const OPEN_MODEL = "pp-open-model";
const RESTRICTED_MODEL = "pp-restricted-model";
const LOGSTORE = "pp-usage";
const CREDENTIAL_REF = "ppsls";

const V2_SIGNATURE = Buffer.from("\r\n\r\n\0\r\nQUIT\n", "binary");

function ipv4Bytes(ip: string): number[] {
  return ip.split(".").map(Number);
}

/** A v2 PROXY (or LOCAL) header over TCP/IPv4, with one ignorable TLV. */
function v2Header(src: string, srcPort: number, command: "proxy" | "local" = "proxy"): Buffer {
  const block = Buffer.from([
    ...ipv4Bytes(src),
    ...ipv4Bytes("127.0.0.1"),
    srcPort >> 8,
    srcPort & 0xff,
    0x01,
    0xbb,
    // PP2_TYPE_NOOP TLV, 2 bytes of padding.
    0x04,
    0x00,
    0x02,
    0xaa,
    0xbb,
  ]);
  const head = Buffer.from([
    command === "proxy" ? 0x21 : 0x20,
    0x11,
    block.length >> 8,
    block.length & 0xff,
  ]);
  return Buffer.concat([V2_SIGNATURE, head, block]);
}

function v1Header(src: string, srcPort: number): Buffer {
  return Buffer.from(`PROXY TCP4 ${src} 127.0.0.1 ${srcPort} 443\r\n`, "ascii");
}

interface RawResponse {
  /** `null` when the gateway closed the connection without answering. */
  status: number | null;
  headers: Record<string, string>;
  body: string;
}

/**
 * One HTTP/1.1 request on a fresh connection that opens with `preamble`.
 * Written by hand because no HTTP client lets a test put bytes ahead of
 * the request (or ahead of the TLS ClientHello).
 */
async function rawChat(
  port: number,
  preamble: Buffer,
  opts: { model: string; marker: string; tls?: boolean; headers?: Record<string, string> },
): Promise<RawResponse> {
  const body = JSON.stringify({
    model: opts.model,
    messages: [{ role: "user", content: opts.marker }],
  });
  const extra = Object.entries(opts.headers ?? {})
    .map(([k, v]) => `${k}: ${v}\r\n`)
