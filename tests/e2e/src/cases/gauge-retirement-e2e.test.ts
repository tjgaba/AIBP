import { createHash } from "node:crypto";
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

// E2E for the gauge-retirement sweep.
//
// Three gauge families are written only from the request (or health-check)
// path, and the recorder registers no idle timeout — so a series whose key
// is deleted is never written again and keeps reporting its last value as
// though it described the present. The documented budget alert has no
// defence against that: the stranded sample carries `details_present=1`
// too, so a key that was over its threshold when it was deleted latches
// the alert until the process restarts.
//
// `aibp_ratelimit_remaining_*` is the family that can be driven with no
// control plane — the value comes from the data plane's own limiter — so
// it is what proves the whole chain here against a real binary: the series
// is registered on a request, the key is deleted from etcd, and the sweep
// running on the periodic upkeep task retires it.
//
// The retired value is asserted as the literal `NaN`, not "absent" and not
// zero. Zero is a MEANINGFUL value on this metric — `remaining_requests 0`
// says the caller is out of quota — so a retirement that zeroed would
// replace a stale claim with a false one. Checking the rendered text
// rather than the parsed samples is deliberate: the harness's sample
// regex does not match `NaN`, so a parsed-only assertion would pass
// equally for "retired", "never emitted" and "series dropped".

const PLAINTEXT = "sk-gauge-retirement";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");
const MODEL = "gr-model";
// A wildcard row: one configured model serving unboundedly many concrete
// names. It is what makes the `model` label's boundedness observable.
const WILDCARD_ROW = "gr-wild/*";

describe("gauge retirement e2e: a deleted key stops reporting", () => {
  let upstream: OpenAiUpstream | undefined;
  let app: SpawnedApp | undefined;
  let seed: SeedClient | undefined;
  let keyId = "";
  let etcdReachable = false;

  async function scrapeText(): Promise<string> {
    const res = await fetch(`${app!.metricsUrl}/metrics`);
    expect(res.ok).toBe(true);
    return res.text();
  }

  /** The `aibp_ratelimit_remaining_requests` line for the seeded key. */
  function remainingLine(scrape: string): string | undefined {
    return scrape
      .split("\n")
      .find(
        (l) =>
          l.startsWith("aibp_ratelimit_remaining_requests{") &&
          l.includes(`api_key_id="${keyId}"`),
      );
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    upstream = await startOpenAiUpstream();
    app = await spawnApp({});
    seed = new SeedClient(etcd, app.etcdPrefix);

    const pk = await seed.createProviderKey({
      display_name: "gr-pk",
      secret: "sk-mock",
      api_base: `${upstream.baseUrl}/v1`,
    });
    await seed.createModel({
      display_name: MODEL,
      provider: "openai",
      model_name: "gpt-4o-mini",
      provider_key_id: pk.id,
    });
