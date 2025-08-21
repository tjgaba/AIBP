import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  ProxyClient,
  SeedClient,
  metricDelta,
  scrapeMetrics,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";
import { harnessRequest } from "../harness/http.js";

// E2E: the `aibp_deployment_*` families read as UPSTREAM health for one
// deployment target, so an attempt that never left the gateway must not
// appear in them. Two kinds of attempt never leave: one the target's own
// rate-limit layers refuse, and — the kind this file pins — one the bridge
// rejects while still assembling the request.
//
// Counting those as `aibp_deployment_failure_responses_total` reports our
// own misconfiguration as provider degradation: an operator watching a
// target's failure rate sees the provider "failing" while the provider was
// never asked anything. The upstream request count is the ground truth
// here — it stays at zero across every measured call.
//
// Two rejection points, because they are raised in different places and a
// fix for one does not imply the other:
//
//   - an unusable secret, caught by the bridge's own `api_key()` guard
//     before any request is built;
//   - an `api_base` that does not parse, which reaches reqwest as a raw
//     string and fails at `send()` as a *builder* error, with no socket
//     ever opened.
//
// Every changed dispatch branch is exercised, not just one: the
// classification is applied at four separate call sites (streaming and
// non-streaming chat, `/v1/messages`, `/v1/responses`) and any of them can
// regress to `dispatched: true` on its own while the others stay correct.
//
// The mirror assertion matters just as much: the attempt is NOT dropped.
// It stays a real attempt in the per-attempt usage events (the rows the
// dashboard log counts), exactly as a rate-limit-refused attempt does. The
// deployment families are the only place it is excluded from.

const CALLER_PLAINTEXT = "sk-dispatch-provenance";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

describe("dispatched provenance e2e: a pre-dispatch failure is not upstream health", () => {
  let app: SpawnedApp | undefined;
  let upstream: OpenAiUpstream | undefined;
  let seed: SeedClient | undefined;
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    // A real, healthy upstream. It exists so "the upstream received
    // nothing" is a measurement rather than an artifact of there being
    // nowhere to send to.
    upstream = await startOpenAiUpstream();
    app = await spawnApp();
    seed = new SeedClient(etcd, app.etcdPrefix);

    // Valid api_base — routing shape is fine — but a secret carrying an
    // embedded newline, which cannot be an Authorization header value.
    // The openai bridge's api_key() guard rejects it before dispatch.
    // (An empty secret is the same error class but never gets this far:
    // the admin schema's min-length check rejects it at admission.)
    const badCredPk = await seed.createProviderKey({
      display_name: "dp-badcred-pk",
      secret: "sk-live\n-injected",
      api_base: `${upstream.baseUrl}/v1`,
    });
    // Usable secret, but an api_base that is not a URL. The schema types
    // api_base as a plain string, so this is admitted; the parse failure
    // surfaces only when reqwest builds the request.
    const badUrlPk = await seed.createProviderKey({
      display_name: "dp-badurl-pk",
      secret: "sk-mock",
      api_base: "ht tp://not a url/v1",
    });

