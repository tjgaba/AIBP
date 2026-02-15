import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: outbound TLS trust is configurable (#860).
//
// An upstream whose certificate is signed by a private CA is the ordinary
// on-prem shape, and before this the gateway had no way to be told about
// one: no `ca_file`, no verification override, and the only working
// mechanism (`SSL_CERT_FILE`) was undocumented and process-wide. What an
// operator saw was a generic 502.
//
// Each scenario runs a fresh gateway against an HTTPS mock upstream whose
// leaf is signed by a throwaway CA:
//
//   1. no TLS config      → 502, and the error names the certificate as
//                           the cause rather than something generic;
//   2. upstream.tls.ca_file → 200;
//   3. upstream.tls.verify: false → 200 without any CA configured;
//   4. SSL_CERT_FILE      → 200, and public roots stay trusted (the
//                           pre-existing mechanism the issue asks to have
//                           documented, pinned so it cannot regress).

const CALLER_PLAINTEXT = "sk-upstream-tls-e2e";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const MODEL = "private-ca-model";

const REPLY = {
  id: "cmpl-private-ca",
  object: "chat.completion",
  created: 1,
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "trusted" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
};

interface Pki {
  dir: string;
  caCertPath: string;
  serverKey: string;
  serverCert: string;
}

/**
 * A throwaway CA and a leaf it signs for 127.0.0.1. Deliberately NOT
 * self-signed at the leaf: the gateway must be shown to trust the *issuer*
 * from `ca_file`, which a self-signed leaf would not distinguish from
 * "trusts anything it was handed".
 */
function makePki(): Pki {
  const dir = mkdtempSync(join(tmpdir(), "aibp-upstream-tls-"));
  const p = (name: string) => join(dir, name);
  const openssl = (args: string[]) =>
    execFileSync("openssl", args, { stdio: ["ignore", "pipe", "pipe"] });

  openssl(["genrsa", "-out", p("ca.key"), "2048"]);
  openssl([
    "req", "-x509", "-new", "-key", p("ca.key"),
