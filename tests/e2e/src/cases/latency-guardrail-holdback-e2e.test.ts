// E2E: a MASKING output guardrail puts the streamed response on the
// hold-back path — nothing reaches the client until the whole response
// scans clean. The caller therefore waits materially longer than the
// upstream took to produce its first chunk, and the two figures must
// show that:
//
//   upstream_ttft_ms      unchanged — the guardrail does not slow the
//                         upstream leg down.
//   downstream_latency_ms covers the whole wait, scan included.
//
// Measuring the caller-facing figure where the upstream chunk arrives
// (rather than where bytes are handed to the client) collapses it to the
// first number and hides the guardrail's cost entirely.
//
// This lives apart from `latency-upstream-downstream-e2e` because the
// guardrail is env-scoped: seeding it in that file would silently push
// its other cases onto the hold-back path too.

import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  pickFreePort,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the UsageEvent carries two latency families measured against
// different clocks (see `UsageEvent` in aibp-obs/src/usage.rs):
//
//   upstream_ttft_ms      attempt-scoped — when the UPSTREAM produced its
//                         first generated chunk.
//   downstream_latency_ms request-scoped — when the CALLER got its first
//                         usable bytes. Includes everything the gateway
//                         did in between.
//
// Two properties pin the split:
//
//  1. With no output guardrail the gateway forwards chunks straight
//     through, so the two figures nearly coincide.
// The hold-back counterpart — where a masking output guardrail makes the
// two diverge — needs an env-scoped guardrail, which would leak into
// every later request here, so it lives in
// `latency-guardrail-holdback-e2e.test.ts` with its own gateway.
//
// It also covers a bug fixed alongside: `/v1/responses` never recorded a
// TTFT at all, so codex-class clients showed a blank figure.

const CALLER_PLAINTEXT = "sk-latency-holdback-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** Inter-chunk gap; the hold-back case pays the whole stream before releasing. */
const CHUNK_GAP_MS = 250;
const CHUNK_COUNT = 4;
/** Total time the upstream spends streaming after its first chunk. */
const STREAM_TAIL_MS = CHUNK_GAP_MS * (CHUNK_COUNT - 1);

interface OtlpReceiver {
  url: string;
  spans: Array<Record<string, string>>;
  close(): Promise<void>;
}

async function startOtlpReceiver(): Promise<OtlpReceiver> {
  const spans: Array<Record<string, string>> = [];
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
                  v.stringValue ?? String(v.intValue ?? v.boolValue ?? "");
              }
              spans.push(attrs);
            }
          }
        }
      } catch {
        // ignore malformed bodies — assertions fail on missing spans
      }
      res.statusCode = 200;
      res.end("{}");
    });
  });
