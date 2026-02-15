import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  waitConfigPropagation,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: guardrails do not apply to the files surface (#1120). An uploaded
// file is a batch of independent requests, not one message, so scanning
// the whole blob as a single synthetic turn answered with one verdict over
// decoded JSON syntax and could rewrite nothing. Screening it per record,
// through the ordinary request chain, is #1120's job.
//
// Every leg here attaches a guardrail whose pattern IS present in the
// fixture, on both hooks and fail-closed, so a scan anywhere on the path
// would refuse. The upstream recorder is the load-bearing half of the
// upload legs: the bytes must reach the provider unchanged.
//
// The last leg is the scope boundary. `/v1/batches` sends a serialised
// JSON request body rather than a caller's blob, and is still screened —
// it fails if the removal was widened past the files surface.

const KEY = "sk-files-guardrail-scope";
const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");

/** The one term the attached row blocks on. It is in every fixture below,
 *  and the `/v1/batches` leg is what proves it still matches — without that
 *  the forwarding legs would pass just as well against a pattern that had
 *  quietly stopped matching anything. */
const BLOCKED_TERM = "zzz-blocked-term-zzz";

/** A blob that is both a policy hit and undecodable: `0xC4` opens a
 *  two-byte sequence and `0xE3` is not a continuation byte, so it is not
 *  valid UTF-8. Both are ways a whole-blob scan could stop the upload. */
const BLOB = Buffer.concat([
  Buffer.from(`{"custom_id":"r1","note":"${BLOCKED_TERM}","raw":"`, "utf8"),
  Buffer.from([0xc4, 0xe3, 0xba, 0xc3]),
  Buffer.from('"}\n', "utf8"),
]);

/** What a download returns, so an output-hook row has a match in it. */
const STORED = Buffer.from(
  `{"custom_id":"r1","response":"${BLOCKED_TERM}"}\n`,
  "utf8",
);

const guardrail = {
  name: "files-guardrail-scope-e2e",
  enabled: true,
  hook_point: "both",
  fail_open: false,
  kind: "keyword",
  patterns: [{ kind: "literal", value: BLOCKED_TERM }],
};

interface JobsUpstream {
  baseUrl: string;
  uploads: Buffer[];
  batches: Buffer[];
  close(): Promise<void>;
}

/** Keeps the RAW upload bytes so a test can assert byte-for-byte
 *  forwarding, and echoes the uploaded `filename` so an output-hook row
 *  has something under the caller's control to match on. */
async function startJobsUpstream(): Promise<JobsUpstream> {
  const uploads: Buffer[] = [];
  const batches: Buffer[] = [];
  const server: Server = createServer((req, res) => {
    res.on("error", () => {});
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const path = (req.url ?? "/").split("?")[0];
      const raw = Buffer.concat(chunks);
      if (req.method === "POST" && path === "/v1/files") {
        uploads.push(raw);
        const echoed =
          /filename="([^"]*)"/.exec(raw.toString("latin1"))?.[1] ??
          "input.jsonl";
        res.statusCode = 200;
        res.setHeader("content-type", "application/json");
        return res.end(
          JSON.stringify({
            id: "file-e2e-in",
            object: "file",
            purpose: "batch",
            filename: echoed,
          }),
        );
      }
