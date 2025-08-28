import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: `provider_key.tls` scopes trust to one endpoint (#860).
//
// The deployment-wide `upstream.tls.ca_file` covers a gateway facing one
// private authority. This covers the other half of the issue: a deployment
// facing more than one, where trust has to be declared where the endpoint is
// declared. One gateway, no `upstream.tls` at all, three Provider Keys:
//
//   - key A points at an endpoint behind CA A and carries CA A inline  → 200
//   - key B points at the same endpoint and carries CA B (wrong issuer) → 502
//   - key C points at the same endpoint with `verify: false`           → 200
//
// B is the one that matters: it shows the per-key CA is actually consulted
// rather than every key inheriting a union of everything configured anywhere.

const CALLER_PLAINTEXT = "sk-provider-key-tls-e2e";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const MODEL_TRUSTED = "pk-tls-trusted";
const MODEL_WRONG_CA = "pk-tls-wrong-ca";
const MODEL_NO_VERIFY = "pk-tls-no-verify";

const REPLY = {
  id: "cmpl-pk-tls",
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

interface Ca {
  certPem: string;
  keyPath: string;
  certPath: string;
}

let dir = "";
const openssl = (args: string[]) =>
  execFileSync("openssl", args, { stdio: ["ignore", "pipe", "pipe"] });

function makeCa(name: string): Ca {
  const keyPath = join(dir, `${name}.key`);
  const certPath = join(dir, `${name}.crt`);
  openssl(["genrsa", "-out", keyPath, "2048"]);
  openssl([
    "req", "-x509", "-new", "-key", keyPath, "-out", certPath,
    "-days", "1", "-sha256", "-subj", `/CN=aibp-e2e-${name}`,
  ]);
  return { certPem: readFileSync(certPath, "utf8"), keyPath, certPath };
}

/** A leaf for 127.0.0.1 signed by `ca`. */
function makeLeaf(name: string, ca: Ca): { key: string; cert: string } {
  const keyPath = join(dir, `${name}.key`);
  const csrPath = join(dir, `${name}.csr`);
  const certPath = join(dir, `${name}.crt`);
  const extPath = join(dir, `${name}.ext`);
  openssl(["genrsa", "-out", keyPath, "2048"]);
  openssl(["req", "-new", "-key", keyPath, "-out", csrPath, "-subj", "/CN=127.0.0.1"]);
