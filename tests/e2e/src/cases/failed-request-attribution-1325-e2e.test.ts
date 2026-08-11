import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, test } from "vitest";
import {
  EtcdClient,
  SeedClient,
  ProxyClient,
  spawnApp,
  startOpenAiUpstream,
  waitConfigPropagation,
  type OpenAiUpstream,
  type SpawnedApp,
} from "../harness/index.js";

// AIBP-Cloud#1325: a request that reached a real provider and came back
// 5xx used to emit `provider="unknown"` on `aibp_proxy_requests_total` —
// the handler failure branches all built their labels from
// `Upstream::default()`. That put one ProviderKey's successes and its
// failures on different series, so `by (provider)` reported a 0% failure
// rate for every real provider and 100% for `unknown`.
//
// The success side of each assertion is the control: the SAME key must
// carry the SAME provider / provider_key labels whether the request
// succeeded or failed, or the failure rate is still not computable.
const CALLER_PLAINTEXT = "sk-attr-1325-caller";
const CALLER_KEY_HASH = createHash("sha256")
  .update(CALLER_PLAINTEXT)
  .digest("hex");

const OK_PK = "attr1325-ok-pk";
const FAIL_PK = "attr1325-fail-pk";
const FAIL2_PK = "attr1325-fail2-pk";
const EMBED_PK = "attr1325-embed-pk";
const WILD_PK = "attr1325-wild-pk";
const GROUP_A_PK = "attr1325-group-a-pk";
const CT_PK = "attr1325-ct-pk";

const OK_MODEL = "attr1325-ok";
const FAIL_MODEL = "attr1325-fail";
const FAIL2_MODEL = "attr1325-fail2";
const GROUP_MODEL = "attr1325-group";
const EMBED_MODEL = "attr1325-embed";
const WILD_ROW = "attr1325-wild/*";
const GROUP_A_MODEL = "attr1325-group-a";
const CT_MODEL = "attr1325-count-tokens";

describe("failed-request upstream attribution #1325 e2e", () => {
  let app: SpawnedApp | undefined;
  const upstreams: OpenAiUpstream[] = [];
  let etcdReachable = false;

  beforeAll(async () => {
    const etcd = new EtcdClient();
    etcdReachable = await etcd.ping();
    if (!etcdReachable) return;

    const ok = await startOpenAiUpstream({ nonStreamBody: chatBody() });
    // Upstream 5xx — the DP folds it into a 502 for the caller, which is
    // the exact shape reported on the issue.
    const failing = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: { message: "upstream is down" } },
    });
    const failing2 = await startOpenAiUpstream({
      status: 503,
      errorBody: { error: { message: "second target is down too" } },
    });
    const embedFailing = await startOpenAiUpstream({
      status: 500,
      errorBody: { error: { message: "embeddings upstream is down" } },
    });
    upstreams.push(ok, failing, failing2, embedFailing);

    app = await spawnApp();
    const seed = new SeedClient(etcd, app.etcdPrefix);

    const seedPair = async (
      pkName: string,
      modelName: string,
      upstream: OpenAiUpstream,
      upstreamModel = "gpt-4o-mini",
    ) => {
      const pk = await seed.createProviderKey({
        display_name: pkName,
        secret: "sk-mock",
        api_base: `${upstream.baseUrl}/v1`,
      });
      await seed.createModel({
        display_name: modelName,
        provider: "openai",
        model_name: upstreamModel,
        provider_key_id: pk.id,
      });
      return pk;
    };

    await seedPair(OK_PK, OK_MODEL, ok);
    await seedPair(FAIL_PK, FAIL_MODEL, failing);
    // The group's first target is its own model: every failed dispatch feeds
    // the target's cooldown, so a target shared with the other specs would be
    // out of rotation by the time the group runs and the request would never
    // fail OVER at all.
    await seedPair(GROUP_A_PK, GROUP_A_MODEL, failing);
    await seedPair(FAIL2_PK, FAIL2_MODEL, failing2);
    await seedPair(EMBED_PK, EMBED_MODEL, embedFailing, "text-embedding-3-small");
    // A wildcard row: `resolve_model` hands dispatch a synthetic Model whose
    // upstream id is the caller's own suffix, so the failure path has to
    // collapse it back to the row's template.
    await seedPair(WILD_PK, WILD_ROW, failing, "*");
    // `/v1/messages/count_tokens` is Anthropic-only and refuses a
    // non-Anthropic adapter at the boundary, so it needs a key that claims
    // one to reach an upstream at all.
    const ctPk = await seed.createProviderKey({
      display_name: CT_PK,
      secret: "sk-mock",
      api_base: `${failing.baseUrl}/v1`,
      provider: "anthropic",
      adapter: "anthropic",
    });
    await seed.createModel({
      display_name: CT_MODEL,
      provider: "anthropic",
      model_name: "claude-3-5-haiku",
      provider_key_id: ctPk.id,
    });

    // Failover group whose targets both fail: the terminal metric must name
    // the LAST attempt, the one whose error the caller was served.
    await seed.createModel({
      display_name: GROUP_MODEL,
      routing: {
        strategy: "failover",
        targets: [{ model: GROUP_A_MODEL }, { model: FAIL2_MODEL }],
      },
    });

    await seed.createApiKey({
      key_hash: CALLER_KEY_HASH,
      allowed_models: [
        OK_MODEL,
        FAIL_MODEL,
        FAIL2_MODEL,
