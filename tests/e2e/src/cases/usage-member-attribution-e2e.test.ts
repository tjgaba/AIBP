import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  awaitWindowHeadroom,
  agentClaims,
  EtcdClient,
  metricDelta,
  ProxyClient,
  scrapeMetrics,
  SeedClient,
  spawnApp,
  startMockIdp,
  startMockSls,
  startOpenAiUpstream,
  waitConfigPropagation,
  waitForSlsLog,
  type MetricSample,
  type MockIdp,
  type MockSls,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// E2E for AIBP-Cloud#1389: the usage event must name the org MEMBER behind
// the request, not just the credential it arrived on.
//
// The ask is "show me Alice's 429s in the last 24h". Before this, the only
// caller identity on a usage row was `api_key_id` (plus a JWT subject), so
// answering it meant enumerating every key Alice owns, querying each, and
// merging by hand — and a member calling through both an API key and OIDC
// would still be split across two identities. `user_id` is snapshotted onto
// the event at request time rather than resolved from `api_key_id` at query
// time, so rebinding or deleting a key cannot re-attribute or erase the
// history it already produced.
//
// Read back off a real Aliyun-SLS export from a real `aibp` binary, so what
// is asserted is the row a consumer actually receives.
//
// The three probes are the claim's real content:
//   - the API-key path stamps the owning member;
//   - a JWT resolving to a DIFFERENT key owned by the SAME member stamps the
//     same member — this is the "one member, several credentials" half of
//     the report, and it is the one a join on api_key_id gets wrong;
//   - an unowned key stamps nobody, so a member filter cannot sweep up
//     traffic that was never theirs.
//
// The last case pins the OTHER half of the report's driving question. A 429
// reaches a caller two ways — the upstream throttled us, or the gateway's
// own rate limit refused the request before any upstream was contacted —
// and only the first is an upstream *attempt*. The gateway's own refusal
// leaves the failure path with zero attempts, which is a genuinely
// different code path (`chat.rs`'s `match charge` zero-attempt arm rather
// than its per-attempt loop). Both must reach the usage feed carrying the
// member, or "show me Alice's 429s" silently answers half the question.

const OWNED_PLAINTEXT = "sk-usage-member-owned";
const UNOWNED_PLAINTEXT = "sk-usage-member-unowned";
const hash = (s: string) => createHash("sha256").update(s).digest("hex");

const CREDENTIAL_REF = "mock";
const SLS_PROJECT = "aibp-e2e-obs";
const LOGSTORE = "usage-member-attribution";

const MODEL = "uma-model";
// A model whose upstream always throttles — the issue's headline scenario
// ("show me Alice's 429s") needs a 429 that actually reaches an upstream and
// therefore produces a per-attempt usage row.
const THROTTLED_MODEL = "uma-throttled";
// A member-owned key whose OWN rpm is 1, so its second request is refused
// by the gateway rather than by any upstream.
const GATEWAY_LIMITED_PLAINTEXT = "sk-usage-member-gateway-limited";
// The member every owned credential in this case belongs to. A uuid-shaped
// value because that is what cp-api projects (`api_keys.user_id`).
const ALICE = "3f1b7c62-9d4e-4a51-8f0b-2c6d5e4a1b90";
// The display name cp-api projects beside that id (AIBP-Cloud#1455). The
// counter carries the pair so "show me Alice's 429s" can be asked with the
// name an operator already knows instead of a uuid they have to go look up.
const ALICE_NAME = "Alice Example";

describe("usage member attribution e2e: a usage row names the org member (#1389)", () => {
  let upstream: OpenAiUpstream | undefined;
  let throttled: OpenAiUpstream | undefined;
  let sls: MockSls | undefined;
  let idp: MockIdp | undefined;
  let app: SpawnedApp | undefined;
  let etcdReachable = false;

  async function chat(
    credential: string,
    marker: string,
    model = MODEL,
  ): Promise<Response> {
    const res = await fetch(`${app!.proxyUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${credential}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: marker }],
      }),
    });
    await res.text();
    return res;
  }

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    sls = await startMockSls();
    idp = await startMockIdp();
    upstream = await startOpenAiUpstream();
    throttled = await startOpenAiUpstream({
      status: 429,
      errorBody: { error: { message: "slow down", type: "rate_limit_error" } },
