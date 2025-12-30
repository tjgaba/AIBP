import { createHash, randomUUID } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startMockSls,
  waitConfigPropagation,
  waitForSlsLog,
  type MockSls,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: a transcription response the gateway cannot decode is scanned as a
// lossy copy, so the bytes `from_utf8_lossy` replaced reach the caller
// having been read by nothing.
//
// Two legs, one per failure policy on the response side, because the whole
// point is that the policy decides:
//
//   fail-closed → the transcript is refused, and the caller is told the
//                 guardrail could not evaluate it rather than that it
//                 objected to the content;
//   fail-open   → the transcript is relayed byte-for-byte, and the usage
//                 row says part of it went unread.
//
// The two rows are attached per MODEL rather than to the environment: a
// chain refuses whenever ANY member both reads the response and fails
// closed on it, so an env-wide fail-closed row would decide the fail-open
// leg too.

const KEY = "sk-audio-unscannable-e2e";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "audio-unscannable";

/** The tag the proxy raises for a body it could not read. */
const UNSCANNABLE_TAG = "unscannable_body";

/** The readable head of the transcript, so a relayed body is recognisable
 *  and a refused one is provably absent. */
const TRANSCRIPT_HEAD = "the transcript ends abruptly here";

/** `response_format=text` answers with a bare transcript. `0xC4` opens a
 *  two-byte sequence and `0xE3` is not a continuation byte, so what the
 *  provider sent is not valid UTF-8 — the tail no scan can cover. */
const TRANSCRIPT = Buffer.concat([
  Buffer.from(TRANSCRIPT_HEAD, "utf8"),
  Buffer.from([0xc4, 0xe3, 0xba, 0xc3]),
]);

interface AudioUpstream {
  url: string;
  close(): Promise<void>;
}

async function startAudioUpstream(): Promise<AudioUpstream> {
  const server: Server = createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      if (req.url?.startsWith("/v1/audio/transcriptions")) {
        res.writeHead(200, { "content-type": "text/plain" });
        res.end(TRANSCRIPT);
        return;
      }
      res.writeHead(404, { "content-type": "application/json" });
      res.end("{}");
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as { port: number }).port;
  return {
    url: `http://127.0.0.1:${port}/v1`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

