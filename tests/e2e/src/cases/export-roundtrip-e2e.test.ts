import { execFile } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  etcdEndpoint,
  ProxyClient,
  SeedClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E: the `aibp export` round-trip — the migration path that closes the
// loop etcd → export → file → same behavior.
//
// A gateway is populated via the seed front door (canonical documents
// written straight to etcd, as the control plane does in managed mode).
// `aibp export` reads that etcd store and emits a resources.yaml; a
// second, file-mode gateway loads the exported file and must be
// observably identical to the etcd-backed one — same /v1/models listing,
// same chat completion, same allowed_models 403. The exported file also
// must carry no live credential at default settings; the provider
// secret is replaced with a ${VAR} placeholder the file-mode gateway
// interpolates from its environment.
//
// Reference: OpenAI Chat Completions API spec
// (https://platform.openai.com/docs/api-reference/chat/create) for the
// proxy surface the case drives.

const execFileP = promisify(execFile);

const BIN_PATH =
  process.env.AIBP_BIN ?? join(process.cwd(), "..", "..", "target", "debug", "aibp");
const ETCD_ENDPOINT = etcdEndpoint();

const CALLER_PLAINTEXT = "sk-export-roundtrip-caller";
const CALLER_KEY_HASH = createHash("sha256").update(CALLER_PLAINTEXT).digest("hex");
// A distinctive marker so the no-leak assertion is unambiguous.
const PROVIDER_SECRET = "sk-provider-secret-must-not-leak-1a2b3c";

/** Extract every `${VAR}` interpolation reference the export emitted. */
function placeholderVars(yaml: string): string[] {
  return [...yaml.matchAll(/\$\{([^}]+)\}/g)].map((m) => m[1]!);
}

describe("aibp export: etcd → export → file round-trip", () => {
  let etcdApp: SpawnedApp | undefined;
  let fileApp: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) {
      // Follow the harness convention: defer to each test's ctx.skip()
      // rather than throwing when etcd is unavailable.
      return;
