import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// A latency the gateway measured is never reported as 0.
//
// Latency travels as whole milliseconds and 0 means "not measured" all the
// way to the console, which stores it as no latency at all. A response
// served from the exact-match cache routinely completes in under a
// millisecond, so before this it was reported as if nothing had been
// measured. A measured figure now reads as at least 1 ms.
//
// Observed through the per-env OTLP/HTTP fan-out, where a 0
// `downstream_latency_ms` is dropped from the span exactly as it is dropped
// from the control-plane row.

const CALLER_PLAINTEXT = "sk-cache-hit-latency-floor";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** Enough hits that a sub-millisecond one is all but certain. */
const HITS = 30;

interface OtlpReceiver {
  url: string;
  spanAttrs: Array<Record<string, string>>;
  /** Exports that did not parse — answered 400 and surfaced by `waitSpan`. */
  errors: string[];
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spanAttrs: Array<Record<string, string>> = [];
  const errors: string[] = [];
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      try {
        const body = JSON.parse(raw);
        for (const rs of body.resourceSpans ?? []) {
          for (const ss of rs.scopeSpans ?? []) {
            for (const span of ss.spans ?? []) {
              const attrs: Record<string, string> = {};
              for (const a of span.attributes ?? []) {
                const v = a.value ?? {};
                attrs[a.key] =
