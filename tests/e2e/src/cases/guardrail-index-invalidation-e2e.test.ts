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
  waitForLogLine,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for what invalidates the runtime guardrail index (AIBP-Cloud#1542).
//
// The index is rebuilt lazily, on the first request that resolves a
// guardrail after the configuration changed, on the worker thread serving
// that request — and building it constructs one runtime instance per
// enabled attachment, each with its own HTTP client. So "what counts as a
// change" is a latency question, not a bookkeeping one: while the index
// keyed on the single global snapshot version, one API-key edit made every
// worker reconstruct every attachment before it could answer anything,
// liveness probes included.
//
// The three things a spec has to hold apart here:
//   - a write to a resource the index does not read must not rebuild it;
//   - a write to an attachment must, and exactly once;
//   - and after either, the guardrails in force must still be the
//     configured ones — a cache that never invalidates would also pass a
//     test that only counted rebuilds.
//
// Rebuilds are observed through the gateway's own `guardrail index
// rebuilt` log line rather than a metric, which is why the app runs at
// `info`.

const CALLER = "sk-guardrail-index-invalidation";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const BLOCK_MARKER = "guardrailindexblockmarker";
const SCREENED_MODEL = "gi-screened";
const UNSCREENED_MODEL = "gi-unscreened";
const LATE_MODEL = "gi-late";
// Enough attachments that a rebuild is a real cost rather than a rounding
// error, without making the seed slow.
const EXTRA_SCOPES = 6;

const REBUILT = /guardrail index rebuilt/;

interface GuardMock {
  baseUrl: string;
  calls: number;
  close(): Promise<void>;
}

// A minimal Lakera Guard `/v2/guard` mock: flags BLOCK_MARKER as a
// prompt attack, passes everything else. Its only job here is to be a
// network-backed guardrail whose enforcement is unambiguous.
async function startGuardMock(): Promise<GuardMock> {
  const state = { calls: 0 };
  const server: Server = createServer((req, res) => {
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString("utf8")));
    req.on("end", () => {
      state.calls += 1;
      let flagged = false;
      try {
        const body = JSON.parse(raw);
        const messages: Array<{ content?: string }> = Array.isArray(body.messages)
          ? body.messages
          : [];
        flagged = messages.some((m) => (m.content ?? "").includes(BLOCK_MARKER));
      } catch {
        // leave defaults
      }
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          flagged,
          payload: [],
          breakdown: flagged
            ? [{ detector_type: "prompt_attack", detected: true }]
            : [],
        }),
      );
    });
  });
  const port = await pickFreePort();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", resolve);
