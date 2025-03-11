import { createHash } from "node:crypto";
import OpenAI, { APIError } from "openai";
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

// E2E: guardrail with `enabled: false` does NOT block requests
// containing forbidden content.
//
// Closes #151 C3.5. The existing guardrail-keyword-e2e and
// guardrail-output-e2e cases both pin the active-block contract.
// Neither verifies the operator-side "turn it off" switch.
//
// Why this matters: a regression that ignored the `enabled` flag
// would leave a guardrail rule effectively un-disablable in
// production. Operators removing a policy mid-incident (or rolling
// out a draft policy with `enabled:false` while iterating on
// patterns) would silently see traffic blocked anyway.
//
// One contract pinned here:
//
//   - With a `Guardrail` carrying `enabled:false` (and otherwise
//     identical to the keyword-block rule in guardrail-keyword-e2e),
//     a request that contains the forbidden literal passes the
//     proxy with 200 AND reaches the upstream (i.e. is fully
//     dispatched, not silently swallowed).
//
// Reference:
//   - Guardrail schema: `crates/aibp-core/src/models/guardrail.rs`
//     (CRUD docs gap tracked in #201)
//   - The active-block contract this disables:
//     `guardrail-keyword-e2e.test.ts`

const CALLER_PLAINTEXT = "sk-gr-disabled-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const FORBIDDEN_WORD = "supersecret";

describe("guardrail disabled-bypass e2e: enabled:false → no block", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    // No admin listener: resources are seeded to etcd and load-state is
    // read from the metrics/status listener.
    app = await spawnApp({ admin: false });
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
