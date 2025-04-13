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

// E2E: `provider_key.resolve_addresses` (AIBP-Cloud#1661).
//
// An upstream reached over a private link that has no DNS entry, while the
// vendor still 404s anything that does not carry its own hostname. The key
// names the vendor's hostname in `api_base` and the link's addresses in
// `resolve_addresses`: the gateway dials one and sends the hostname.
//
// Every base URL below names `vendor-1661.invalid`, a name that cannot
// resolve (RFC 2606 reserves `.invalid`), so nothing here can pass by
// accident — reaching the mock at all proves the override was applied, and
// the key without it is the mutation that must fail.

const CALLER_PLAINTEXT = "sk-resolve-addresses-e2e";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

/** The hostname the vendor requires in `Host`, and that no resolver knows. */
const VENDOR_HOST = "vendor-1661.invalid";
const LOOPBACK = "127.0.0.1";

const MODEL_HTTP = "resolve-http";
const MODEL_UNRESOLVED = "resolve-absent";
const MODEL_EMBEDDINGS = "resolve-embeddings";
const MODEL_HTTPS = "resolve-https";
const MODEL_FAILOVER = "resolve-failover";

/**
 * A loopback address nothing in this spec binds. The mocks listen on
 * `127.0.0.1` only, so a connection to this address on the same port is
 * refused immediately — which is what makes it a usable first entry for
 * the ordering case.
 */
const DEAD_LOOPBACK = "127.0.0.2";

const CHAT_REPLY = {
  id: "cmpl-resolve-address",
  object: "chat.completion",
  created: 1,
  model: "gpt-4o-mini",
  choices: [
    {
      index: 0,
      message: { role: "assistant", content: "reached over the private link" },
      finish_reason: "stop",
    },
  ],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
};

const EMBEDDING_VECTOR = [0.25, 0.5, 0.75];
const EMBEDDINGS_REPLY = {
  object: "list",
  model: "text-embedding-3-small",
  data: [{ object: "embedding", index: 0, embedding: EMBEDDING_VECTOR }],
  usage: { prompt_tokens: 2, total_tokens: 2 },
};

let dir = "";
const openssl = (args: string[]) =>
  execFileSync("openssl", args, { stdio: ["ignore", "pipe", "pipe"] });

/** A self-signed CA, and a leaf it issues for `VENDOR_HOST`. */
function makeCaAndLeaf(): { caPem: string; key: string; cert: string } {
  const caKey = join(dir, "ca.key");
  const caCert = join(dir, "ca.crt");
  openssl(["genrsa", "-out", caKey, "2048"]);
  openssl([
    "req", "-x509", "-new", "-key", caKey, "-out", caCert,
    "-days", "1", "-sha256", "-subj", "/CN=aibp-e2e-resolve-ca",
  ]);

  const leafKey = join(dir, "leaf.key");
  const leafCsr = join(dir, "leaf.csr");
  const leafCert = join(dir, "leaf.crt");
  const leafExt = join(dir, "leaf.ext");
  openssl(["genrsa", "-out", leafKey, "2048"]);
  openssl(["req", "-new", "-key", leafKey, "-out", leafCsr, "-subj", `/CN=${VENDOR_HOST}`]);
  // DNS, deliberately: no `IP:127.0.0.1`. The certificate is valid for the
  // vendor's NAME and for nothing else, so a gateway that verified against
  // the address it dialled would fail this.
  writeFileSync(leafExt, `subjectAltName=DNS:${VENDOR_HOST}\n`, "utf8");
  openssl([
